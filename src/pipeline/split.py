"""Leakage-safe train/validation/test split (paper, Section 2.1.3).

The dataset is partitioned into train/validation/test at a ratio of
10,487 : 1,498 : 2,996, with transformed instances derived from the same
original instance assigned to the SAME partition to avoid data leakage
(i.e., split by group_id, not by instance id).
"""
import argparse
import json
import random
from collections import defaultdict

RATIO = (10487, 1498, 2996)  # paper, Section 2.1.3 / Table 3 split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="annotated JSONL (Stage 1 + Stage 2)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=97)
    args = ap.parse_args()

    groups = defaultdict(list)
    with open(args.inp, encoding="utf-8") as f:
        for line in f:
            inst = json.loads(line)
            groups[inst["group_id"]].append(inst)

    rng = random.Random(args.seed)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    n = sum(len(v) for v in groups.values())
    n_train = round(n * RATIO[0] / sum(RATIO))
    n_valid = round(n * RATIO[1] / sum(RATIO))

    splits = {"train": [], "valid": [], "test": []}
    for gid in group_ids:
        insts = groups[gid]
        if len(splits["train"]) + len(insts) <= n_train:
            splits["train"].extend(insts)
        elif len(splits["valid"]) + len(insts) <= n_valid:
            splits["valid"].extend(insts)
        else:
            splits["test"].extend(insts)

    import os
    os.makedirs(args.outdir, exist_ok=True)
    for name, insts in splits.items():
        with open(f"{args.outdir}/{name}.jsonl", "w", encoding="utf-8") as f:
            for inst in insts:
                f.write(json.dumps(inst, ensure_ascii=False) + "\n")
        print(f"{name}: {len(insts)} instances")
    assert not ({i["id"] for s in splits.values() for i in s} -
                {i["id"] for v in groups.values() for i in v}), "instance lost in split"


if __name__ == "__main__":
    main()
