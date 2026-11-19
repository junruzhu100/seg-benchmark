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
  classification : output the binary label "yes" (premises have a valid
                   entailment) or "no" (otherwise)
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

# config arch -> fairseq arch (pre-trained baselines use fairseq's registered
# architectures; GPT2-large follows a causal language-modeling objective, see
# Appendix A.4 of the paper)
FAIRSEQ_ARCH = {
    "t5-large": "t5-large",
    "bart-large": "bart_large",
    "gpt2-large": "gpt2_large",
    "lstm": "lstm",
}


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
    arch = FAIRSEQ_ARCH[cfg["model"]["arch"]]
    pretrained = cfg["model"].get("pretrained_from")
    # GPT2 is finetuned by concatenating premises and conclusions with a causal
    # language modeling objective (paper, Appendix A.4); the other baselines
    # use the seq2seq translation task.
    is_causal_lm = cfg["model"]["arch"].startswith("gpt2")
    cmd = [
        "fairseq-train" if split == "train" else "fairseq-generate",
        cfg["data"]["train"] if split == "train" else cfg["data"]["test"],
        "--task", "language_modeling" if is_causal_lm else "translation",
        "--arch", arch,
        "--criterion", "label_smoothed_cross_entropy",
        "--label-smoothing", str(cfg["loss"]["label_smoothing"]),
        "--optimizer", cfg["optimization"]["optimizer"],
        "--lr-scheduler", cfg["optimization"]["lr_scheduler"],
        "--batch-size", str(cfg["batch"]["batch_size"]),
        "--max-epoch", str(tr["max_epoch"]),
        "--lr", str(tr["lr"]),
    ]
    if split == "generate":
        cmd += ["--beam", str(gen["beam"])]  # beam 1 for GPT2, 5 for the others
    if pretrained:
        cmd += ["--finetune-from-model", str(pretrained)]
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
        # binary label: "yes" for premises having valid entailments,
        # "no" otherwise (paper, Section 2.2.1, Task 1)
        return "yes" if instance["label"] == "valid" else "no"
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
