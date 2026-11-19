"""Middle-term identification for Stage 1 / Stage 2.

Implements the template-based extraction described in the paper
(Section 2.1.1 and Appendix A.2): for each WorldTree table, a human-designed
template defines the required and preferred columns used for premise
retrieval, and the middle term is extracted from P1 accordingly
(e.g., "temperature of the liquid").

Note on table names: the paper refers to table families with hyphenated names
("IF-THEN" rule tables, Section 2.1.1), whereas WorldTree V2.1 ships the
tablestore as IFTHEN.tsv, KINDOF.tsv, PARTOF.tsv, ... . `_resolve_template_key`
maps the shipped file names onto the published template names, so the same
template file is used both in the paper and in the reconstruction code.
"""
import json
import re


# Tables whose rows follow the generic "<entity> is <property>" pattern are
# handled by the PROPERTY template family (paper, Appendix A.2).
_PROPERTY_TABLE_PREFIXES = ("PROP-",)
_PROPERTY_TABLES = {
    "MADEOF", "USEDFOR", "ACTION", "COMPARISON", "SYNONYMY", "EXAMPLES",
    "INSTANCES", "NAMES", "HABITAT", "LOCATIONS", "MEASUREMENTS", "OPPOSITES",
}


def load_templates(path):
    """Load per-table middle-term templates.

    JSON format (see annotation/middle_term_templates.md for the full spec):
    {
      "IF-THEN": {
        "required_columns":  ["CONDITION", "OUTCOME"],
        "preferred_columns": ["CONDITION-SUBJECT"],
        "pattern": "if (?P<middle>.+?) \\w+,? then .+"
      },
      ...
    }
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _resolve_template_key(table, templates):
    """Map a WorldTree V2.1 table file name to a published template name."""
    if table in templates:
        return table
    canon = table.replace("-", "").upper()
    for key in templates:
        if key.replace("-", "").upper() == canon:
            return key
    if table.startswith(_PROPERTY_TABLE_PREFIXES) or table in _PROPERTY_TABLES:
        return "PROPERTY" if "PROPERTY" in templates else None
    return None


def extract_middle_term(p1_text, table, templates):
    """Extract the middle term from a P1 sentence using the table template."""
    key = _resolve_template_key(table, templates)
    if key is None:
        return None
    tpl = templates[key]
    m = re.search(tpl.get("pattern", ""), p1_text, flags=re.IGNORECASE)
    if not m:
        return None
    middle = m.group("middle").strip()
    return middle if middle else None
