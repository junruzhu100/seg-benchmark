# Middle-Term Templates (Appendix A.2)

Middle terms are extracted using **human-designed templates per WorldTree
table** (paper, Section 2.1.1 and Appendix A.2: "For each table in the
WorldTree, we manually define templates describing columns selected for
retrieving candidate premises"). For each table, a template defines:

| Field | Meaning |
|---|---|
| `required_columns` | Columns that MUST contribute text to the retrieved premise pair; retrieval without them is rejected. |
| `preferred_columns` | Columns that SHOULD be present for the premise to be considered natural; missing ones lower the candidate's rank. |
| `pattern` | Regular expression with a named group `(?P<middle>...)` used to extract the middle term from P1 (e.g., "temperature of the liquid"). |

## Template families

The machine-readable file consumed by the pipeline is
`annotation/middle_term_templates.json`; it follows exactly the schema above
(see `src/pipeline/middle_term.py`). It defines five template families, which
mirror the table families referred to in the paper:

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
    "pattern": "(?P<middle>.+?) (?:usually |sometimes |often |always |rarely |generally |can |could |may |might |will )*causes? .+",
    "example_p1": "using less resources usually causes money to be saved",
    "middle_term": "using less resources"
  },
  "PART-OF": {
    "required_columns": ["PART", "WHOLE"],
    "preferred_columns": ["PART-PROPERTY"],
    "pattern": "(?P<middle>.+?) (?:is|are) (?:a )?part of .+",
    "example_p1": "feathers are a part of a bird",
    "middle_term": "feathers"
  },
  "PROPERTY": {
    "required_columns": ["ENTITY", "PROPERTY"],
    "preferred_columns": ["VALUE"],
    "pattern": "(?P<middle>.+?) is .+",
    "example_p1": "salt is soluble in water",
    "middle_term": "salt"
  }
}
```

The `CAUSE` and `PART-OF` patterns accept the auxiliary / adverbial forms used
in the WorldTree V2.1 sentences (e.g. "acid **can cause** chemical change",
"feathers **are a part of** a bird") as well as the paper's examples.

## Table-name mapping (WorldTree V2.1)

The paper uses hyphenated family names (e.g. "IF-THEN rule tables"), while
WorldTree V2.1 `tablestore/v2.1/tables/` ships 81 files with names such as
`IFTHEN.tsv`, `KINDOF.tsv`, `PARTOF.tsv`, `CAUSE.tsv` and `PROP-*.tsv`.
`src/pipeline/middle_term.py::_resolve_template_key` maps the shipped file
names onto these five families (exact match, then hyphen-insensitive match,
then the `PROP-*` / property-style tables to `PROPERTY`).

The five families are the templates published with this repository. Tables
outside these families have no template and are skipped during subset
reconstruction, so the reconstruction scope is limited to these five families.
Expanding the template file to all 81 tables is a straightforward extension
and does not change the protocol described in the paper.
