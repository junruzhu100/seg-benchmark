"""Run the full SEG evaluation for one model's predictions.

Reports the metrics of the paper (Tables 5-7):
  classification : standard / pairwise / group accuracy, precision, recall, F1
  generation     : standard / pairwise / group validation + surface metrics
                   (BLEU, ROUGE-1/2, BERTScore, SentenceBERT, BLEURT, BLEURT†)
  multitask      : accuracy and validation (standard / pairwise / group)

Usage:
  python src/evaluation/run_eval.py --preds outputs/t5/pred.jsonl --split test
"""
import argparse
import json

from src.evaluation.metrics import (
    accuracy,
    classification_correct,
    group_accuracy,
    multitask_category_correct,
    multitask_valid,
    pairwise_accuracy,
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="JSONL with gold fields + 'prediction'")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    insts = load_jsonl(args.preds)

    cls = [i for i in insts if i["task"] == "classification"]
    if cls:
        c = lambda i: classification_correct(i["prediction"], i)  # noqa: E731
        tp = sum(1 for i in cls if i["label"] == "valid" and c(i))
        fp = sum(1 for i in cls if i["label"] != "valid" and c(i))
        fn = sum(1 for i in cls if i["label"] == "valid" and not c(i))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print("classification")
        print(f"  standard accuracy {accuracy(cls, c):.1%}")
        print(f"  pairwise accuracy {pairwise_accuracy(cls, c):.1%}")
        print(f"  group accuracy    {group_accuracy(cls, c):.1%}")
        print(f"  precision {prec:.1%}  recall {rec:.1%}  f1 {f1:.1%}")

    gen = [i for i in insts if i["task"] == "generation"]
    if gen:
        v = lambda i: bool(i.get("human_valid"))  # human-judged validity  # noqa: E731
        print("generation (validation is human-judged; see human_eval_template.csv)")
        print(f"  standard validation {accuracy(gen, v):.1%}")
        print(f"  pairwise validation {pairwise_accuracy(gen, v):.1%}")
        print(f"  group validation    {group_accuracy(gen, v):.1%}")

    mt = [i for i in insts if i["task"] == "multitask"]
    if mt:
        c = lambda i: multitask_category_correct(i["prediction"], i)  # noqa: E731
        v = lambda i: multitask_valid(i["prediction"], i)             # noqa: E731
        print("multitask")
        print(f"  accuracy  standard {accuracy(mt, c):.1%}  pairwise {pairwise_accuracy(mt, c):.1%}  group {group_accuracy(mt, c):.1%}")
        print(f"  validation standard {accuracy(mt, v):.1%}  pairwise {pairwise_accuracy(mt, v):.1%}  group {group_accuracy(mt, v):.1%}")


if __name__ == "__main__":
    main()
