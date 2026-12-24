# SEG: Single-step Textual Entailment Generation Benchmark

Official repository for the paper:

> **Can Pre-Trained Models Really Generate Single-Step Textual Entailment?**
> Junru Zhu, Chunlei Hu, Runmin Zhou, Qingqing Li
> School of Computer and Information Technology, Anhui University of Applied Technology

SEG is a human-annotated benchmark for **Generating Textual Entailment (GTE)**:
given two premises (P1, P2), a model must (a) judge whether a valid entailment
jointly derivable from both premises exists, and (b) if so, generate it as a
grammatically complete sentence; otherwise it must output the NVE
(*No Valid Entailment*) label.

- **14,981 instances**, built in two stages:
  - *Stage 1* — 6,677 base instances retrieved from the
    [WorldTree](https://allenai.org/data/worldtree) knowledge base
    (81 relational tables), following the logical chain
    `P1 → Middle Term → P2 → Entailment`;
  - *Stage 2* — 8,304 complementary instances produced by **7 manually designed
    lexical-semantic transformations** (Synonym, Antonym, Hypernym, Hyponym,
    Paraphrase, Negation, DoubleNegation).
- **Split**: train/validation/test = 10,487 : 1,498 : 2,996, with transformed
  instances derived from the same original instance assigned to the same
  partition to avoid data leakage.
- **Three task variants**: classification, generation, and multi-task.
- **Robustness metrics**: standard / pairwise / group accuracy (classification)
  and standard / pairwise / group validation (generation), together with
  surface-similarity metrics (BLEU, ROUGE, BERTScore, SentenceBERT, BLEURT),
  a human-rating-finetuned **BLEURT†**, and an **ensemble metric** (MLP)
  trained to predict human validity judgments.

## Repository contents

```
├── configs/               # hyperparameter configurations (Section: Experimental Parameters)
├── src/
│   ├── pipeline/          # dataset construction pipeline (Section: Construction of the SEG Dataset)
│   ├── training/          # training entry points built on Fairseq
│   └── evaluation/        # metrics, ensemble metric, BLEURT† fine-tuning
├── annotation/            # annotation guidelines, review protocol, middle-term templates (Appendix A.2 / A.6)
├── examples/              # annotated examples published in the paper (Figure 1, Table A2)
└── docs/                  # data availability statement
```

## Data availability

The SEG benchmark is constructed from the publicly available WorldTree
knowledge base, and the full construction pipeline — including all seven
transformations — is released in `src/pipeline/` and described in the paper
(Section 2.1 and Appendices A.2–A.3). Representative annotated examples are
provided in `examples/` (also shown in Figure 1 and Appendix A.5 / Table A2 of
the paper). See `docs/DATA_AVAILABILITY.md` for details.

The tablestore snapshot used for the reconstruction in Section 3.6 is
**WorldTree V2.1 (February 2020)**, distributed as
`WorldtreeExplanationCorpusV2.1_Feb2020.zip` from the
[Explanation Bank](http://www.cognitiveai.org/explanationbank). Its
`tablestore/v2.1/tables/` directory contains exactly the 81 tables described
in the paper (the V2.1 README records "Tablestore refactor, now includes 81
tables"), and `tablestore/v2.1/tableindex.txt` lists all 81 table files.

## Reproduction overview

```bash
# 1. obtain WorldTree (AllenAI) and build the Elasticsearch index
python src/pipeline/build_index.py --worldtree /path/to/worldtree/tables

# 2. Stage 1: retrieve base instances (P1 → middle term → P2)
python src/pipeline/stage1_retrieval.py --index worldtree --out data/stage1.jsonl

# 3. Stage 2: generate complementary instances via the 7 transformations
python src/pipeline/stage2_transformations.py --in data/stage1.jsonl --out data/stage2.jsonl

# 4. split (10,487 : 1,498 : 2,996, leakage-safe)
python src/pipeline/split.py --in data/stage2.jsonl --outdir data/split

# 5. train baselines (Fairseq, single Tesla V100)
python src/training/train.py --config configs/t5_large.yaml --task classification
python src/training/train.py --config configs/t5_large.yaml --task generation
python src/training/train.py --config configs/t5_large.yaml --task multitask

# 6. evaluate
python src/evaluation/run_eval.py --preds outputs/t5/pred.jsonl --split test
```

## Zero-shot LLM evaluation (Section 3.6)

```bash
# 1. reconstruct a stratified 600-instance subset (75 per transformation +
#    75 untransformed originals) for re-annotation
python src/pipeline/reconstruct_subset.py --worldtree /path/to/worldtree/tables

# 2. annotate following annotation/guidelines.md, then evaluate
#    (models used in the paper: DeepSeek-V3 and Qwen2.5-72B-Instruct,
#     both called via the SiliconFlow OpenAI-compatible endpoint)
export OPENAI_API_KEY=sk-...
python src/evaluation/run_zeroshot_llm.py --data data/m1_subset/subset600_annotated.jsonl \
    --model deepseek-ai/DeepSeek-V3 --task classification \
    --base-url https://api.siliconflow.cn/v1
python src/evaluation/run_zeroshot_llm.py --data data/m1_subset/subset600_annotated.jsonl \
    --model Qwen/Qwen2.5-72B-Instruct --task multitask \
    --base-url https://api.siliconflow.cn/v1
```

## Baselines

| Model | Type | Decoding |
|---|---|---|
| T5-large | pre-trained seq2seq | beam = 5 |
| BART-large | pre-trained seq2seq | beam = 5 |
| GPT2-large | pre-trained autoregressive | beam = 1 |
| LSTM (2-layer enc/dec, hidden 512) | trained from scratch | beam = 5 |

## License

Code and annotation materials are released under the MIT License (see `LICENSE`).

## Citation

If you use the code or the benchmark construction pipeline, please cite the
paper (see `CITATION.cff`).
