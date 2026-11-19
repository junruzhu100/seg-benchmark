"""Fine-tune BLEURT on human validity ratings -> BLEURT†
(paper, Section 2.2.3, Table 4, and the BLEURT footnote).

Protocol from the paper's footnote:
  - 1,000 pairs of (reference, candidate) textual conclusions are annotated
    for validity: valid ones score "1", invalid ones score "-1";
  - 800 pairs are used for fine-tuning and 200 for testing the correlation
    with human ratings.

BLEURT† reaches tau = 0.653 with human ratings in the paper (Table 4).
"""
import argparse
import json
import os
import random


def load_pairs(path):
    """JSONL: {"reference": ..., "candidate": ..., "score": 1 | -1}"""
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="1,000 annotated pairs (JSONL)")
    ap.add_argument("--out", default="checkpoints/bleurt-ft")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pairs = load_pairs(args.pairs)
    assert len(pairs) == 1000, "the protocol uses exactly 1,000 annotated pairs"
    random.Random(args.seed).shuffle(pairs)
    train, test = pairs[:800], pairs[800:]   # 800 fine-tune / 200 test

    # Fine-tune with the official BLEURT checkpoint, e.g.:
    #   python -m bleurt.finetune \
    #     --init_checkpoint=BLEURT-20 \
    #     --train_tfrecord=train.tfrecord --dev_tfrecord=test.tfrecord
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train.jsonl"), "w", encoding="utf-8") as f:
        for p in train:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "test.jsonl"), "w", encoding="utf-8") as f:
        for p in test:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(train)} train / {len(test)} test pairs to {args.out}; "
          "fine-tune BLEURT-20 on them (see module docstring)")


if __name__ == "__main__":
    main()
