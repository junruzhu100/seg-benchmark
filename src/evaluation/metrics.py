"""SEG evaluation metrics (paper, Section 2.2.3, Evaluation Metrics).

Classification metrics
  standard accuracy : a single prediction is correct
  pairwise accuracy : a pair of predictions is accurate iff BOTH the original
                      and the transformed instance are predicted correctly
  group accuracy    : accurate iff the original instance AND ALL of its
                      complementary instances are predicted correctly

Generation metrics
  standard / pairwise / group validation : the same three formulations applied
                      to human-validated correctness of generated entailments
                      (a generated output is counted valid only if it is a
                      logically valid entailment of both premises, not merely
                      a grammatically correct conclusion)

Multi-task validation (paper, Section 2.2.1, Task 3)
  a generated output is valid iff (1) the predicted category is correct
  (valid entailment vs NVE), and (2) the generated content is a valid
  entailment (logically consistent with both premises, i.e., not NVE)
"""
from collections import defaultdict

NVE_PHRASE = "no valid entailment"


def _groups(instances):
    g = defaultdict(list)
    for inst in instances:
        g[inst["group_id"]].append(inst)
    return g


def accuracy(instances, correct):
    """standard accuracy / validation."""
    n = len(instances)
    return sum(1 for inst in instances if correct(inst)) / n if n else 0.0


def pairwise_accuracy(instances, correct):
    """pairwise: original instance + one transformed instance, both correct."""
    total, hit = 0, 0
    for members in _groups(instances).values():
        origin = [m for m in members if m["transformation"] == "Origin"]
        comp = [m for m in members if m["transformation"] != "Origin"]
        for o in origin:
            for c in comp:
                total += 1
                hit += int(correct(o) and correct(c))
    return hit / total if total else 0.0


def group_accuracy(instances, correct):
    """group: the original and ALL complementary instances correct."""
    total, hit = 0, 0
    for members in _groups(instances).values():
        total += 1
        hit += int(all(correct(m) for m in members))
    return hit / total if total else 0.0


def classification_correct(pred, gold):
    """Task 1 label check: "yes" = premises have a valid entailment,
    "no" = otherwise (paper, Section 2.2.1, Task 1)."""
    pred_t = pred.strip().lower()
    return (pred_t == "yes") == (gold["label"] == "valid")


def multitask_category_correct(pred, gold):
    """Category accuracy in the multi-task setting: the model must output the
    NVE phrase iff no valid entailment exists (paper, Table 7 caption,
    condition (1))."""
    pred_is_nve = pred.strip().lower() == NVE_PHRASE
    return pred_is_nve == (gold["label"] != "valid")


def multitask_valid(pred, gold):
    """Multi-task validity (paper, Table 7 caption): category correct AND
    (for valid instances) generated content is a valid entailment."""
    pred_t = pred.strip().lower()
    pred_is_nve = pred_t == NVE_PHRASE
    if (gold["label"] == "valid") == pred_is_nve:
        return False  # condition (1) failed
    if gold["label"] != "valid":
        return True   # correctly predicted NVE
    return gold.get("human_valid", False)  # condition (2), human-judged
