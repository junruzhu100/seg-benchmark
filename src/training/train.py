"""Training entry point for the SEG baselines.

Wraps Fairseq (fairseq-train / fairseq-generate) with the hyperparameters
from configs/*.yaml, which mirror the paper's "Experimental Parameters"
section:

  - cross-entropy loss with label smoothing 0.1
  - mini-batch size 32
  - pre-trained models (T5-large / BART-large / GPT2-large): 10 epochs, lr 2e-5
  - LSTM (2-layer enc/dec, hidden 512, trained from scratch): 20 epochs, lr 1e-3
  - Adafactor optimizer with polynomial learning-rate decay
  - single Tesla V100 GPU

Tasks (paper, Section 2.2.1, Task Definition):
  classification : output the judgment token (valid entailment exists / NVE)
  generation     : output the entailment sentence (instances with valid
                   entailments only)
  multitask      : output either the short phrase "no valid entailment" or
                   any valid entailment derived from the premises
"""
import argparse
import os
import subprocess

import yaml

NVE_PHRASE = "no valid entailment"  # multitask output for NVE (paper, Task 3)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base_path = cfg.get("inherits")
    if base_path:
        with open(base_path, encoding="utf-8") as f:
            base = yaml.safe_load(f)
        base.update({k: v for k, v in cfg.items() if k != "inherits"})
        for k in ("loss", "optimization", "batch", "data", "hardware"):
            if k in base and k in cfg:
                base[k].update(cfg[k])
        cfg = base
    return cfg


def build_fairseq_cmd(cfg, task, split):
    tr, gen = cfg["training"], cfg["generation"]
    cmd = [
        "fairseq-train" if split == "train" else "fairseq-generate",
        cfg["data"]["train"] if split == "train" else cfg["data"]["test"],
        "--task", "translation",
        "--arch", cfg["model"]["arch"] if cfg["model"]["arch"] == "lstm" else "transformer",
        "--criterion", "label_smoothed_cross_entropy",
        "--label-smoothing", str(cfg["loss"]["label_smoothing"]),
        "--optimizer", cfg["optimization"]["optimizer"],
        "--lr-scheduler", cfg["optimization"]["lr_scheduler"],
        "--batch-size", str(cfg["batch"]["batch_size"]),
        "--max-epoch", str(tr["max_epoch"]),
        "--lr", str(tr["lr"]),
        "--beam", str(gen["beam"]),
    ]
    if cfg["model"]["arch"] == "lstm":
        cmd += [
            "--encoder-layers", str(cfg["model"]["encoder_layers"]),
            "--decoder-layers", str(cfg["model"]["decoder_layers"]),
            "--encoder-hidden-size", str(cfg["model"]["hidden_size"]),
            "--decoder-hidden-size", str(cfg["model"]["hidden_size"]),
        ]
    return cmd


def format_source(instance, task):
    return f"premise1: {instance['premise1']} premise2: {instance['premise2']}"


def format_target(instance, task):
    if task == "classification":
        return "valid entailment" if instance["label"] == "valid" else NVE_PHRASE
    if task == "generation":
        return instance["conclusion"]
    return instance["conclusion"] if instance["label"] == "valid" else NVE_PHRASE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task", choices=["classification", "generation", "multitask"], required=True)
    ap.add_argument("--split", default="train", choices=["train", "generate"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.task == "generation":
        print("note: generation task uses only instances with valid entailments")
    cmd = build_fairseq_cmd(cfg, args.task, args.split)
    print(" ".join(cmd))
    if os.environ.get("SEG_DRY_RUN") != "1":
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
