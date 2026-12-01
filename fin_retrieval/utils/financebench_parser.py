"""Extract page text and tables from FinanceBench PDFs."""

import argparse
import json
import re
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from typing import TypedDict

import pymupdf

NUMERIC_CELL = re.compile(r"\(?[+−-]?\s*[$€£]?\s*\d[\d,.]*\s*%?\)?")


class PageRecord(TypedDict):
    text: str
    table: dict[str, dict]
    page_number: int
    document_name: str
    dataset_name: str


def _page_text(page: pymupdf.Page, table_regions: list[pymupdf.Rect]) -> str:
    if not table_regions:
        return page.get_text(sort=True).strip()

    words = page.get_text("words", sort=True)
    lines = []
    for _, line in groupby(words, key=lambda word: (word[5], word[6])):
        outside = []
        for x0, y0, x1, y1, word, *_ in line:
            midpoint = ((x0 + x1) / 2, (y0 + y1) / 2)
            if not any(region.contains(midpoint) for region in table_regions):
                outside.append(word)
        if outside:
            lines.append(" ".join(outside))
    return "\n".join(lines)


def _looks_tabular(rows: list[list[str | None]], strategy: str) -> bool:
    populated = [[cell.strip() for cell in row if cell and cell.strip()] for row in rows]
    populated = [row for row in populated if row]
    if strategy == "lines":
        return any(len(row) >= 2 for row in populated)

    # Aligned prose can also produce a text grid. Require repeated numeric columns.
    numeric_rows = sum(
        sum(bool(NUMERIC_CELL.fullmatch(cell)) for cell in row) >= 2
        for row in populated
    )
    return numeric_rows >= 2 and numeric_rows * 2 >= len(populated)


def parse_financebench_pdf(path: str | Path) -> Iterator[PageRecord]:
    """Yield one record per physical PDF page in zero-based order."""
    path = Path(path)
    with pymupdf.open(path) as document:
        for page in document:
            detected = []
            paths = None if page.rotation else page.get_drawings()
            for strategy in ("lines", "text"):
                candidates = page.find_tables(paths=paths, strategy=strategy).tables
                for candidate in candidates:
                    rows = candidate.extract()
                    if _looks_tabular(rows, strategy):
                        # Prefer a full text grid over overlapping single ruled rows.
                        priority = 2 if len(rows) == 1 else int(strategy == "text")
                        detected.append((priority, pymupdf.Rect(candidate.bbox), rows))

            selected = []
            for _, region, rows in sorted(detected, key=lambda table: table[0]):
                if not any(region.intersects(previous) for previous, _ in selected):
                    selected.append((region, rows))
            selected.sort(key=lambda table: (table[0].y0, table[0].x0))

            yield {
                "text": _page_text(page, [region for region, _ in selected]),
                "table": {
                    str(number): {"rows": rows}
                    for number, (_, rows) in enumerate(selected, start=1)
                },
                "page_number": page.number,
                "document_name": path.stem,
                "dataset_name": "financebench",
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="PDF files to parse")
    args = parser.parse_args()
    # Recent PyMuPDF releases print a layout recommendation to stdout.
    disable_layout_tip = getattr(pymupdf, "no_recommend_layout", None)
    if disable_layout_tip is not None:
        disable_layout_tip()
    for path in args.paths:
        for record in parse_financebench_pdf(path):
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
