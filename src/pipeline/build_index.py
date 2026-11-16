"""Build the Elasticsearch index over the WorldTree tables.

Corresponds to the retrieval infrastructure used in Stage 1 and Stage 2
(paper, Section 2.1 "Construction of the SEG Dataset"): P2 candidates are
retrieved from the whole WorldTree with Elasticsearch and filtered by the
relevance scores returned by the search engine.

WorldTree contains 81 relational tables; each table is organized by a
particular kind of relation (e.g., the "IF-THEN" rule tables), and the
columns of a table represent roles/arguments of that relation.
"""
import argparse
import json
from pathlib import Path

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk


def iter_worldtree_rows(tables_dir: Path):
    """Yield one document per WorldTable row.

    Each document keeps the table name (the relation type), the row id, and
    every column so that middle-term templates (annotation/middle_term_templates.md)
    can refer to required/preferred columns per table.
    """
    for table_file in sorted(Path(tables_dir).glob("*.tsv")):
        table_name = table_file.stem
        with open(table_file, encoding="utf-8") as f:
            header = f.readline().rstrip("\n").split("\t")
            for row_id, line in enumerate(f):
                values = line.rstrip("\n").split("\t")
                yield {
                    "table": table_name,
                    "row_id": row_id,
                    "columns": dict(zip(header, values)),
                    "text": " ".join(v for v in values if v),
                }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worldtree", required=True, help="dir with WorldTree *.tsv tables")
    ap.add_argument("--index", default="worldtree")
    ap.add_argument("--es", default="http://localhost:9200")
    args = ap.parse_args()

    es = Elasticsearch(args.es)
    if es.indices.exists(index=args.index):
        es.indices.delete(index=args.index)
    es.indices.create(
        index=args.index,
        body={"mappings": {"properties": {
            "table": {"type": "keyword"},
            "row_id": {"type": "integer"},
            "columns": {"type": "object", "enabled": False},
            "text": {"type": "text"},
        }}},
    )
    bulk(es, ({"_index": args.index, "_source": d} for d in iter_worldtree_rows(args.worldtree)))
    print(f"indexed WorldTree tables into Elasticsearch index '{args.index}'")


if __name__ == "__main__":
    main()
