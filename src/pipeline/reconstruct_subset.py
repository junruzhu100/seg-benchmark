"""Reconstruct an evaluation subset of SEG (used for the zero-shot evaluation
of modern LLMs reported in Section 3.6 of the paper).

Background: the premise pairs and their transformations are produced
mechanically by the SEG construction pipeline (Sections 2.1.1-2.1.2), while
the entailment conclusions / NVE labels require human annotation following
annotation/guidelines.md. This script regenerates the mechanical part and
samples a stratified subset for re-annotation:

  1. load the WorldTree tables (*.tsv);
  2. retrieve P1 -> middle term -> P2 (the original pipeline used
     Elasticsearch with a relevance-score >= 7 filter; this reconstruction
     uses a BM25 ranking via rank_bm25 and keeps the top candidates, see
     retrieve_p2 below);
  3. apply the 7 lexical-semantic transformations to valid premises
     (src/pipeline/lexical_substitution.py; TextFlint is used for the latter
     three transformations when installed, otherwise the documented
     rule-based rewrites are used);
  4. stratified-sample PER_GROUP instances per group (7 transformations + the
     untransformed originals), default 75 x 8 = 600 instances.

Output: a JSONL with empty "conclusion"/"label" fields plus an annotation
CSV (same schema as annotation/annotation_form_example.csv). After human
annotation, feed the completed JSONL to src/evaluation/run_zeroshot_llm.py.

Prerequisites:
  pip install rank_bm25 nltk
  python -m nltk.downloader wordnet stopwords

Note: this reconstructs a *comparable* subset from the public WorldTree
tablestore; it does not (and cannot) recover the original SEG test instances.
"""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.pipeline.middle_term import extract_middle_term, load_templates
from src.pipeline.stage2_transformations import TRANSFORMATIONS

PER_GROUP = 75  # 75 x (7 transformations + origin) = 600 instances (Section 3.6)


def load_worldtree_rows(tables_dir):
    """Load every WorldTree table row as a candidate sentence.

    WorldTree V2.1 marks annotation-only columns with a ``[SKIP]`` prefix
    (COMMENTS / DEP / UID). Those columns must not be concatenated into a
    natural-language premise; they are still preserved in ``columns`` for
    bookkeeping. Rows can also carry a trailing ``#<id> <uuid>`` comment,
    which is stripped from the sentence.
    """
    rows = []
    for table_file in sorted(Path(tables_dir).glob("*.tsv")):
        with open(table_file, encoding="utf-8") as f:
            header = f.readline().rstrip("\n").split("\t")
            keep = [i for i, col in enumerate(header)
                    if col.strip() and not col.startswith("[SKIP]")]
            for line in f:
                values = line.rstrip("\n").split("\t")
                words = [values[i].strip() for i in keep
                         if i < len(values) and values[i].strip()]
                text = re.sub(r"\s+#\S+.*$", "", " ".join(words)).strip()
                if text:
                    rows.append({"table": table_file.stem, "text": text,
                                 "columns": dict(zip(header, values))})
    return rows


def retrieve_p2(bm25, docs, p1_text, middle_term, rng, top_k=3):
    """BM25 stand-in for the Elasticsearch P2 retrieval (paper, Stage 1):
    candidates are ranked by relevance and at most 3 are kept as P2."""
    scores = bm25.get_scores(middle_term.lower().split())
    ranked = sorted(range(len(docs)), key=lambda i: -scores[i])
    out = []
    for i in ranked:
        if scores[i] <= 0 or docs[i]["text"] == p1_text:
            continue
        out.append(docs[i])
        if len(out) >= top_k:
            break
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worldtree", required=True, help="dir with WorldTree *.tsv tables")
    ap.add_argument("--templates", default="annotation/middle_term_templates.json")
    ap.add_argument("--out", default="data/subset600.jsonl")
    ap.add_argument("--annotation-csv", default="data/subset600_for_annotation.csv")
    ap.add_argument("--per-group", type=int, default=PER_GROUP)
    ap.add_argument("--max-tries", type=int, default=200000,
                    help="sampling attempts before giving up (groups may fall short)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = load_worldtree_rows(args.worldtree)
    by_table = defaultdict(list)
    for r in rows:
        by_table[r["table"]].append(r)
    templates = load_templates(args.templates)
    bm25 = BM25Okapi([r["text"].lower().split() for r in rows])

    pool = defaultdict(list)  # transformation name -> instances
    table_names = sorted(by_table)
    # Keep sampling until every group (Origin + the 7 transformations) reaches
    # per_group, so the subset stays stratified per_group x 8 as stated in
    # Section 3.6. Transformations with low rule-based success (e.g. Paraphrase
    # without TextFlint) simply need more samples; install textflint for the
    # full Appendix A.3 behaviour.
    target_groups = ["Origin"] + list(TRANSFORMATIONS)
    seen = defaultdict(set)  # group -> {(premise1, premise2)} for de-duplication
    tries = 0
    while tries < args.max_tries and any(len(pool[g]) < args.per_group for g in target_groups):
        tries += 1
        table = rng.choice(table_names)
        p1 = rng.choice(by_table[table])
        middle = extract_middle_term(p1["text"], table, templates)
        if not middle:
            continue
        cands = retrieve_p2(bm25, rows, p1["text"], middle, rng)
        if not cands:
            continue
        base = {
            "group_id": f"recon-{tries}",
            "premise1": p1["text"],
            "middle_term": middle,
            "premise2": cands[0]["text"],
            "source_table_p1": table,
            "source_table_p2": cands[0]["table"],
        }
        base["id"] = f'{base["group_id"]}-origin'
        base["transformation"] = "Origin"
        base["stage"] = 1
        base["conclusion"] = None
        base["label"] = None
        key = (base["premise1"], base["premise2"])
        if key not in seen["Origin"]:
            seen["Origin"].add(key)
            pool["Origin"].append(base)
        # apply the 7 transformations to the same premise pair
        for name, fn in TRANSFORMATIONS.items():
            new_p2, changed = fn(base["premise2"], middle)
            if not changed:
                continue
            tkey = (base["premise1"], new_p2)
            if tkey in seen[name]:
                continue
            inst = dict(base)
            inst["id"] = f'{base["group_id"]}-{name.lower()}'
            inst["transformation"] = name
            inst["stage"] = 2
            inst["premise2"] = new_p2
            seen[name].add(tkey)
            pool[name].append(inst)

    subset = []
    for name in ["Origin"] + list(TRANSFORMATIONS):
        subset.extend(pool[name][: args.per_group])
    rng.shuffle(subset)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for inst in subset:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")

    # annotation sheet: same schema as annotation/annotation_form_example.csv
    with open(args.annotation_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance_id", "premise1", "premise2", "transformation",
                    "annotator_judgment", "conclusion", "rejected", "reject_reason"])
        for inst in subset:
            w.writerow([inst["id"], inst["premise1"], inst["premise2"],
                        inst["transformation"], "", "", "false", ""])

    counts = defaultdict(int)
    for inst in subset:
        counts[inst["transformation"]] += 1
    print(f"wrote {len(subset)} instances to {args.out}")
    print(f"annotation sheet: {args.annotation_csv}")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")
    print("next: annotate (annotation/guidelines.md), then run "
          "src/evaluation/run_zeroshot_llm.py")


if __name__ == "__main__":
    main()
