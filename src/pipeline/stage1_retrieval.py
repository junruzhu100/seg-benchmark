"""Stage 1: retrieve base instances from the WorldTree knowledge base.

Implements the logical chain "P1 -> Middle Term -> P2 -> Entailment"
(paper, Section 2.1.1, Stage 1):

  1. P1 Retrieval            Randomly select a relational table (e.g., the
                             "IF-THEN" rule tables) from WorldTree, then
                             randomly choose a sentence as P1 from the table.
  2. Middle Term Identification
                             Based on human-designed templates (Appendix A.2),
                             extract the middle term (e.g., "temperature of the
                             liquid") from P1.
  3. P2 Retrieval            Given P1 and the middle term, retrieve P2 from the
                             whole WorldTree with Elasticsearch; candidates are
                             filtered by the relevance scores (>= 7) returned by
                             the search engine, and at most 3 candidates are
                             kept as P2.
  4. Human Annotation        Conclusions are annotated by a professional
                             annotation team (see annotation/guidelines.md and
                             review_protocol.md, Appendix A.6 of the paper).

Per Appendix A.2, words are stemmed and stopwords are removed before the
query is built.

Output: JSONL, one base instance per line.
"""
import argparse
import json
import random

from elasticsearch import Elasticsearch
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from src.pipeline.middle_term import extract_middle_term, load_templates

MAX_P2_CANDIDATES = 3    # "we keep at most 3 candidates as P2" (paper, Stage 1)
MIN_RELEVANCE = 7.0      # "filtered based on the relevance scores (>= 7)" (paper, Stage 1)

_STOPWORDS = set(stopwords.words("english"))
_STEMMER = PorterStemmer()


def _normalize_query(text):
    """Stem words and remove stopwords before querying (paper, Appendix A.2)."""
    return " ".join(
        _STEMMER.stem(w) for w in text.lower().split() if w not in _STOPWORDS
    )


def retrieve_p1(es, index, rng):
    """Step 1: randomly select a relational table, then a sentence as P1."""
    tables = [b["key"] for b in es.search(
        index=index, body={"size": 0, "aggs": {"t": {"terms": {"field": "table", "size": 81}}}}
    )["aggregations"]["t"]["buckets"]]
    table = rng.choice(tables)
    hit = es.search(index=index, body={
        "size": 1,
        "query": {"function_score": {
            "query": {"term": {"table": table}},
            "random_score": {"seed": rng.randrange(2**31)},
        }},
    })["hits"]["hits"][0]["_source"]
    return table, hit


def retrieve_p2(es, index, p1_text, middle_term, rng):
    """Step 3: Elasticsearch retrieval, relevance-score (>= 7) filter, top-3."""
    res = es.search(index=index, body={
        "size": 50,
        "query": {"bool": {
            "must": {"match": {"text": _normalize_query(middle_term)}},
            "must_not": {"match_phrase": {"text": p1_text}},
        }},
    })
    # candidates are filtered by the relevance scores (>= 7) returned by the
    # search engine, and at most 3 candidates are kept as P2 (paper, Stage 1)
    candidates = [h for h in res["hits"]["hits"] if h["_score"] >= MIN_RELEVANCE]
    rng.shuffle(candidates)
    return [h["_source"] for h in candidates[:MAX_P2_CANDIDATES]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="worldtree")
    ap.add_argument("--es", default="http://localhost:9200")
    ap.add_argument("--templates", default="annotation/middle_term_templates.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6677,  # Stage 1 size (paper, Table 3)
                    help="number of base instances to retrieve (6,677 in the paper)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    es = Elasticsearch(args.es)
    rng = random.Random(args.seed)
    templates = load_templates(args.templates)

    with open(args.out, "w", encoding="utf-8") as fout:
        for i in range(args.n):
            table, p1 = retrieve_p1(es, args.index, rng)
            middle = extract_middle_term(p1["text"], table, templates)
            if not middle:
                continue
            for j, p2 in enumerate(retrieve_p2(es, args.index, p1["text"], middle, rng)):
                fout.write(json.dumps({
                    "id": f"stage1-{i}-{j}",
                    "group_id": f"stage1-{i}",       # same original instance -> same split partition
                    "stage": 1,
                    "transformation": "Origin",
                    "premise1": p1["text"],
                    "middle_term": middle,
                    "premise2": p2["text"],
                    "source_table_p1": table,
                    "source_table_p2": p2["table"],
                    # 'conclusion' and 'label' are filled by human annotation
                    # (annotation/guidelines.md): a grammatically complete
                    # entailment jointly derived from both premises, or "NVE".
                    "conclusion": None,
                    "label": None,
                }, ensure_ascii=False) + "\n")
    print(f"wrote Stage 1 base instances to {args.out}")


if __name__ == "__main__":
    main()
