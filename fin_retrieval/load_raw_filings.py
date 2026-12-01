"""Parse local FinanceBench and FinDER filings and load their pages into Postgres."""

import argparse
import multiprocessing
import os
from collections import Counter
from pathlib import Path

from psycopg.types.json import Jsonb

from fin_retrieval.utils import db_utils
from fin_retrieval.utils.financebench_parser import PageRecord, parse_financebench_pdf
from fin_retrieval.utils.finder_parser import parse_finder_html

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS rag.financebench_finder_raw (
    dataset_name text NOT NULL CHECK (dataset_name IN ('financebench', 'finder')),
    document_name text NOT NULL,
    page_number integer NOT NULL CHECK (page_number >= 0),
    text text NOT NULL,
    "table" jsonb NOT NULL CHECK (jsonb_typeof("table") = 'object'),
    PRIMARY KEY (dataset_name, document_name, page_number)
)
"""

UPSERT_PAGE = """
INSERT INTO rag.financebench_finder_raw
    (dataset_name, document_name, page_number, text, "table")
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (dataset_name, document_name, page_number)
DO UPDATE SET text = EXCLUDED.text, "table" = EXCLUDED."table"
"""


def _parse_document(path: Path) -> list[PageRecord]:
    if path.suffix == ".pdf":
        return list(parse_financebench_pdf(path))
    return list(parse_finder_html(path))


def load_raw_filings(data_dir: Path, conninfo: str, workers: int) -> Counter[str]:
    paths = sorted((data_dir / "financebench" / "pdfs").glob("*.pdf"))
    html_paths = sorted((data_dir / "finder" / "10k").glob("*.html"))
    if not paths or not html_paths:
        raise ValueError("Expected PDFs under financebench/pdfs and HTML files under finder/10k")
    paths.extend(html_paths)

    pages_loaded: Counter[str] = Counter()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        with db_utils.connect(conninfo) as connection:
            db_utils.create(connection, CREATE_TABLE)
            records = pool.imap_unordered(_parse_document, paths)
            for index, pages in enumerate(records, start=1):
                db_utils.write(
                    connection,
                    UPSERT_PAGE,
                    (
                        (page["dataset_name"], page["document_name"], page["page_number"],
                         page["text"], Jsonb(page["table"]))
                        for page in pages
                    ),
                )
                pages_loaded.update(page["dataset_name"] for page in pages)
                if index % 25 == 0 or index == len(paths):
                    print(f"Processed {index}/{len(paths)} filings", flush=True)

    return pages_loaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dbname", help="Database name (defaults to libpq settings)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    conninfo = ""
    if args.dbname:
        from psycopg.conninfo import make_conninfo

        conninfo = make_conninfo(dbname=args.dbname)
    for dataset, count in sorted(load_raw_filings(args.data_dir, conninfo, args.workers).items()):
        print(f"Committed {count:,} {dataset} pages")


if __name__ == "__main__":
    main()
