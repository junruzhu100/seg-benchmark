"""Zero-shot evaluation of modern instruction-tuned LLMs on a (reconstructed)
SEG subset (paper, Section 3.6, Table 9).

Protocol (Section 3.6):
  - full reconstructed subset, zero-shot prompting, no task-specific
    fine-tuning, temperature 0;
  - Task 1 (classification): the model answers "yes" when a valid entailment
    can be jointly derived from the two premises, "no" otherwise; metric:
    standard accuracy;
  - Task 3 (multi-task): the model outputs either a valid entailment jointly
    derived from the premises or the short phrase "no valid entailment";
    metrics: category accuracy plus standard validation judged by human
    evaluation on 100 randomly sampled outputs per model (Section 2.2.3).

Works with any OpenAI-compatible chat API (DeepSeek-V3, Qwen2.5, GPT-4o, ...):

  export OPENAI_API_KEY=sk-...
  # DeepSeek-V3 (SiliconFlow), one of the two models in Table 9:
  python src/evaluation/run_zeroshot_llm.py --data data/subset600_annotated.jsonl \
      --model deepseek-ai/DeepSeek-V3 --task classification \
      --base-url https://api.siliconflow.cn/v1
  # Qwen2.5-72B-Instruct (DashScope compatible mode), the other model in Table 9:
  python src/evaluation/run_zeroshot_llm.py --data data/subset600_annotated.jsonl \
      --model qwen2.5-72b-instruct --task multitask \
      --base-url https://dashscope.aliyuncs.com/compatible-mode/v1

Use --dry-run to print the prompts of the first two instances without calling
the API.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation.metrics import (  # noqa: E402
    accuracy,
    classification_correct,
    multitask_category_correct,
)

CLS_INSTRUCTION = (
    "Premise 1: {p1}\nPremise 2: {p2}\n"
    "Can a valid entailment (a logically valid conclusion) be jointly derived "
    "from both premises? Answer with exactly one word: \"yes\" or \"no\"."
)
MT_INSTRUCTION = (
    "Premise 1: {p1}\nPremise 2: {p2}\n"
    "If a valid entailment (a logically valid conclusion) can be jointly "
    "derived from both premises, write it as one grammatically complete "
    "sentence. Otherwise, output exactly: no valid entailment"
)
SYSTEM = "You are an expert in logical reasoning and textual entailment."


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def build_prompt(inst, task):
    tmpl = CLS_INSTRUCTION if task == "classification" else MT_INSTRUCTION
    return tmpl.format(p1=inst["premise1"], p2=inst["premise2"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="annotated subset JSONL")
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["classification", "multitask"], required=True)
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    ap.add_argument("--out", default=None, help="predictions JSONL (default: outputs/<model>_<task>.jsonl)")
    ap.add_argument("--human-sample", type=int, default=100,
                    help="outputs sampled for human validation (Task 3)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    insts = load_jsonl(args.data)
    insts = [i for i in insts if i.get("label") in ("valid", "nve", "NVE")]
    for i in insts:  # normalize label casing
        i["label"] = "valid" if i["label"] == "valid" else "nve"
    print(f"{len(insts)} annotated instances loaded")

    if args.dry_run:
        for inst in insts[:2]:
            print("=" * 60)
            print(build_prompt(inst, args.task))
        return

    from openai import OpenAI
    client = OpenAI(base_url=args.base_url)  # reads OPENAI_API_KEY

    out_path = args.out or f"outputs/{args.model.replace('/', '_')}_{args.task}.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    preds = []
    with open(out_path, "w", encoding="utf-8") as f:
        for k, inst in enumerate(insts):
            pred = None
            for attempt in range(4):  # retry with backoff on transient errors
                try:
                    resp = client.chat.completions.create(
                        model=args.model,
                        temperature=0,
                        messages=[{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": build_prompt(inst, args.task)}],
                    )
                    pred = resp.choices[0].message.content.strip()
                    break
                except Exception as e:
                    if attempt == 3:
                        raise
                    wait = 2 ** attempt * 2
                    print(f"  retry {attempt + 1}/3 for {inst['id']} "
                          f"after {type(e).__name__}; waiting {wait}s")
                    time.sleep(wait)
            rec = dict(inst)
            rec["task"] = args.task
            rec["prediction"] = pred
            preds.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(insts)} done")

    if args.task == "classification":
        c = lambda i: classification_correct(i["prediction"], i)  # noqa: E731
        print(f"standard accuracy (Task 1): {accuracy(preds, c):.1%}  "
              f"[fill into Table 9, Accuracy column]")
    else:
        c = lambda i: multitask_category_correct(i["prediction"], i)  # noqa: E731
        print(f"category accuracy (Task 3): {accuracy(preds, c):.1%}")
        # human-validation sample (paper: 100 randomly sampled outputs per model)
        sample = random.Random(42).sample(preds, min(args.human_sample, len(preds)))
        csv_path = out_path.replace(".jsonl", "_human_eval.csv")
        with open(csv_path, "w", encoding="utf-8-sig") as f:
            f.write("sample_id,instance_id,model,premise1,premise2,"
                    "reference_conclusion,generated_output,human_valid,notes\n")
            for j, rec in enumerate(sample):
                row = [j, rec["id"], args.model, rec["premise1"], rec["premise2"],
                       rec.get("conclusion") or "no valid entailment",
                       rec["prediction"].replace("\n", " "), "", ""]
                f.write(",".join('"' + str(c).replace('"', '""') + '"' for c in row) + "\n")
        print(f"human-evaluation sheet: {csv_path}  "
              f"[fill human_valid 0/1, then standard validation = mean(human_valid); "
              f"fill into Table 9, Validation column]")


if __name__ == "__main__":
    main()
