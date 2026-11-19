# Middle-Term Templates (Appendix A.2)

Middle terms are extracted using **human-designed templates per WorldTree
table**. For each table, a template defines:

| Field | Meaning |
|---|---|
| `required_columns` | Columns that MUST contribute text to the retrieved premise pair; retrieval without them is rejected. |
| `preferred_columns` | Columns that SHOULD be present for the premise to be considered natural; missing ones lower the candidate's rank. |
| `pattern` | Regular expression with a named group `(?P<middle>...)` used to extract the middle term from P1 (e.g., "temperature of the liquid"). |

## Example templates

```json
{
  "IF-THEN": {
    "required_columns": ["CONDITION", "OUTCOME"],
    "preferred_columns": ["CONDITION-SUBJECT", "OUTCOME-SUBJECT"],
    "pattern": "if (?P<middle>.+?) \\w+,? then .+",
    "example_p1": "if the temperature of the liquid decreases, then the liquid will freeze",
    "middle_term": "the temperature of the liquid"
  },
  "KIND-OF": {
    "required_columns": ["MEMBER", "CATEGORY"],
    "preferred_columns": ["MEMBER-PROPERTY"],
    "pattern": "(?P<middle>.+?) (?:is|are) a kind of .+",
    "example_p1": "trilobite fossils are a kind of index fossil",
    "middle_term": "trilobite fossils"
  },
  "CAUSE": {
    "required_columns": ["CAUSE", "EFFECT"],
    "preferred_columns": ["CAUSE-AGENT"],
    "pattern": "(?P<middle>.+?)(?: \\w+ly)? causes? .+",
    "example_p1": "using less resources usually causes money to be saved",
    "middle_term": "using less resources"
  }
}
```

The machine-readable file consumed by the pipeline is
`annotation/middle_term_templates.json`; it follows exactly the schema above
(see `src/pipeline/middle_term.py`).
