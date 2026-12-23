# Data Availability

对应论文的 *Data Availability Statement*：

- **Code** — the full training code is released in `src/`
  (pipeline / training / evaluation), built on the
  [Fairseq](https://github.com/pytorch/fairseq) framework.
- **Hyperparameter configurations** — released in `configs/`
  (batch size 32, label smoothing 0.1, Adafactor with polynomial decay,
  10 epochs at lr 2e-5 for pre-trained models, 20 epochs at lr 1e-3 for the
  LSTM trained from scratch, beam 5 for all models except GPT2 with beam 1).
- **Annotation templates** — released in `annotation/`
  (annotation guidelines, two-round review protocol, and the per-table
  middle-term templates of Appendix A.2 with required/preferred column
  specifications).
- **Source knowledge base** — the SEG benchmark is constructed from the
  publicly available [WorldTree](https://allenai.org/data/worldtree)
  knowledge base; the full construction pipeline, including all seven
  transformations, is described in Section 2.1 and Appendices A.2–A.3 of the
  paper and implemented in `src/pipeline/`.
- **Representative annotated examples** — provided in `examples/`
  (identical to Figure 1 and Appendix A.5 / Table A2 of the paper).

The released materials comprise the training code, hyperparameter
configurations, annotation templates and guidelines, the full construction
pipeline, the 600-instance evaluation subset with its labels and human-review
artifacts, the zero-shot LLM results, and the pipeline-validation script with
per-table statistics. The premise-construction and transformation stages can be
reproduced end-to-end from the public WorldTree knowledge base; instance labels
require re-annotation following the released `annotation/guidelines.md`.
