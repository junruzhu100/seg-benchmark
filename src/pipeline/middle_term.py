"""Middle-term identification for Stage 1 / Stage 2.

Implements the template-based extraction described in the paper
(Section 2.1.1 and Appendix A.2): for each WorldTree table, a human-designed
template defines the required and preferred columns used for premise
retrieval, and the middle term is extracted from P1 accordingly
(e.g., "temperature of the liquid").
"""
import json
import re


def load_templates(path):
    """Load per-table middle-term templates.

    JSON format (see annotation/middle_term_templates.md for the full spec):
    {
      "IF-THEN": {
        "required_columns":  ["CONDITION", "OUTCOME"],
        "preferred_columns": ["CONDITION-SUBJECT"],
        "pattern": "if (?P<middle>.+?), then .+"
      },
      ...
    }
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_middle_term(p1_text, table, templates):
    """Extract the middle term from a P1 sentence using the table template."""
    tpl = templates.get(table)
    if tpl is None:
        return None
    m = re.search(tpl.get("pattern", ""), p1_text, flags=re.IGNORECASE)
    if not m:
        return None
    middle = m.group("middle").strip()
    return middle if middle else None
