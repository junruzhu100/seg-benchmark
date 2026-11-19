# SEG Annotation Guidelines

These guidelines correspond to the annotation protocol described in the paper
(Section 2.1.1 "Human Annotation of Entailments", Section 2.1.3 "Quality
Control and Dataset Statistics", and Appendix A.6 "Annotation Protocol").

## 1. Task definitions

For each premise pair (P1, P2), annotators are instructed to:

1. judge whether a **valid entailment jointly derivable from both premises**
   exists;
2. if so, **write the entailment as a grammatically complete sentence**
   (a conclusion derived from both premises);
3. if not, assign the **NVE** label (*No Valid Entailment*, originally noted
   as NVC).

Annotations for valid entailments must satisfy two criteria:

1. the entailment must be **jointly derived from both premises**; and
2. the entailment must be **grammatically intact**.

### Rejection safeguard

Annotators may reject instances whose premises they judge **unnatural**;
the rejection rate is kept **below 5%**.

## 2. Workforce

- Annotators are recruited from a **professional annotation provider**.
- Admission requires passing a **qualifying test with accuracy ≥ 80%**
  on a pilot set of premise pairs; the qualifying pilot consists of premise
  pairs sampled from WorldTree.
- 80 annotators qualified and completed a training course covering
  **scientific vocabulary**, **syllogistic reasoning patterns**, and
  **edge cases** (negation scope, quantifier ambiguity, spurious lexical
  overlap).
- Annotators are divided into:
  - **construction teams** — generating entailments / NVE labels;
  - **review teams** — validating annotation quality.

## 3. Two-round review mechanism

See `review_protocol.md` (paper, Section 2.1.3).

## 4. Stage 2 annotations

After premises are obtained through the 7 lexical-semantic transformations,
the **same procedure as in Stage 1** is used to annotate the result
(either a valid entailment or the NVE label).

## 5. Middle-term identification and retrieval

Middle terms are extracted with human-designed templates (Appendix A.2;
see `middle_term_templates.md`). For each WorldTree table, the templates
define the **required** and **preferred** columns used for premise retrieval.
Retrieved P2 candidates are filtered by the Elasticsearch relevance scores
(>= 7), and at most three candidates are retained per middle term.

For the lexical substitutions in Stage 2, replacement words are drawn from
**WordNet senses disambiguated by a BERT-based word-sense-disambiguation
model**, followed by **grammar correction** (Appendix A.3).
