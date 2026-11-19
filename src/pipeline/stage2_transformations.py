"""Stage 2: generate complementary instances via 7 lexical-semantic
transformations (paper, Section 2.1.2, Stage 2; Table 2).

The 7 transformations and their functions (paper, Table 2):

  Lexical Replacement Transformations
    Synonym      e.g., "decrease -> fall"
    Antonym      e.g., "decrease -> increase"
    Hypernym     e.g., "liquid -> object"
    Hyponym      e.g., "liquid -> raindrop"
  Logical Structure Transformations
    Negation         inserting "not", e.g., "will decrease -> will not decrease"
    DoubleNegation   e.g., "will decrease -> will not increase"
    Paraphrase       e.g., "The temperature of the liquid -> The liquid's temperature"

Lexical substitutions (the first four transformations) draw replacement words
from WordNet senses, disambiguated by a BERT-based word-sense-disambiguation
model; the latter three (Paraphrase / Negation / DoubleNegation) are produced
with TextFlint (BackTrans / ReverseNeg / DoubleDenial). All transformed
premises go through Gingerit grammar correction
(Appendix A.3; see src/pipeline/lexical_substitution.py).

After transformation, premises are annotated with the same procedure as in
Stage 1 (either a valid entailment or the NVE label), producing 8,304
complementary instances (paper, Table 3).
"""
import argparse
import json

from src.pipeline.lexical_substitution import (
    substitute_antonym,
    substitute_hypernym,
    substitute_hyponym,
    substitute_synonym,
    paraphrase,
    insert_negation,
    double_negation,
)

TRANSFORMATIONS = {
    "Synonym":        substitute_synonym,
    "Antonym":        substitute_antonym,
    "Hypernym":       substitute_hypernym,
    "Hyponym":        substitute_hyponym,
    "Paraphrase":     paraphrase,
    "Negation":       insert_negation,
    "DoubleNegation": double_negation,
}


def apply_transformation(fn, instance):
    """Apply one transformation to the middle term of a base instance.

    Only the lexical form of the middle term in the premises is modified;
    the annotation procedure then decides whether the entailment remains
    valid or flips to NVE (paper, Section 2.1.2 and Table 2).
    """
    new_p2, changed = fn(instance["premise2"], instance["middle_term"])
    if not changed:
        return None
    out = dict(instance)
    out["premise2"] = new_p2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Stage 1 JSONL (annotated)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    n_written = 0
    with open(args.inp, encoding="utf-8") as fin, open(args.out, "w", encoding="utf-8") as fout:
        for line in fin:
            inst = json.loads(line)
            inst["group_id"] = inst.get("group_id", inst["id"])
            fout.write(json.dumps(inst, ensure_ascii=False) + "\n")
            n_written += 1
            # Transformations are applied only to instances with valid
            # entailments from Stage 1 (paper, Section 2.1.2).
            if inst.get("label") != "valid":
                continue
            for name, fn in TRANSFORMATIONS.items():
                t = apply_transformation(fn, inst)
                if t is None:
                    continue
                t["id"] = f'{inst["id"]}-{name.lower()}'
                t["transformation"] = name
                t["stage"] = 2
                # re-annotation required (valid entailment or NVE label)
                t["conclusion"] = None
                t["label"] = None
                fout.write(json.dumps(t, ensure_ascii=False) + "\n")
                n_written += 1
    print(f"wrote {n_written} instances (Stage 1 + transformed Stage 2) to {args.out}")


if __name__ == "__main__":
    main()
