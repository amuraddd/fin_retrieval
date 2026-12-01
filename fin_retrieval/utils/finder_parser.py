"""Extract page text and tables from FinDER 10-K HTML filings."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING

from lxml import html

if TYPE_CHECKING:
    from fin_retrieval.utils.financebench_parser import PageRecord

BLOCK_TAGS = {
    "address", "article", "blockquote", "br", "dd", "div", "dl", "dt", "footer",
    "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "ol", "p", "pre",
    "section", "tr", "ul",
}
HIDDEN_STYLE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", re.I)
PAGE_BREAK = re.compile(
    r"(?:^|;)\s*(?:page-)?break-(before|after)\s*:\s*(?:always|page|left|right)\b",
    re.I,
)


def _visible_text(element: html.HtmlElement) -> Iterator[str]:
    if element.tag in BLOCK_TAGS:
        yield "\n"
    yield element.text or ""
    for child in element:
        yield from _visible_text(child)
        yield child.tail or ""
    if element.tag in BLOCK_TAGS:
        yield "\n"


def _clean_lines(parts: list[str]) -> str:
    lines = (" ".join(line.split()) for line in "".join(parts).splitlines())
    return "\n".join(line for line in lines if line)


def _extract_table(element: html.HtmlElement) -> dict:
    rows = []
    spans = []
    for row_index, row in enumerate(element.xpath("./tr | ./*[self::thead or self::tbody or self::tfoot]/tr")):
        cells = []
        for col_index, cell in enumerate(row.xpath("./th | ./td")):
            cells.append(" ".join("".join(_visible_text(cell)).split()))
            if cell.get("rowspan", "1") != "1" or cell.get("colspan", "1") != "1":
                spans.append({
                    "row": row_index,
                    "cell": col_index,
                    "rowspan": cell.get("rowspan", "1"),
                    "colspan": cell.get("colspan", "1"),
                })
        rows.append(cells)

    table = {"rows": rows}
    if spans:
        table["spans"] = spans
    caption = element.find("caption")
    if caption is not None:
        table["caption"] = " ".join("".join(_visible_text(caption)).split())
    return table


def _is_layout_table(table: dict) -> bool:
    rows = table["rows"]
    if len(rows) != 1 or "caption" in table:
        return False
    # Some filings place each bullet in a separate one-row layout table.
    cells = [cell for cell in rows[0] if cell and cell not in {"•", "·", "▪", "●"}]
    return len(cells) == 1


def _page_events(element: html.HtmlElement) -> Iterator[str | dict | None]:
    """Emit text fragments, table dictionaries, and page breaks (None)."""
    breaks = set(PAGE_BREAK.findall(element.get("style", "").lower()))
    if "before" in breaks:
        yield None

    tag = element.tag
    table = (
        _extract_table(element)
        if tag == "table" and next(element.iterdescendants("table"), None) is None
        else None
    )
    if table and table["rows"] and (
        element.get("role") != "presentation" and not _is_layout_table(table)
    ):
        yield table
        yield "\n"
    else:
        if tag in BLOCK_TAGS or tag in {"td", "th"}:
            yield "\n"
        yield element.text or ""
        for child in element:
            yield from _page_events(child)
            yield child.tail or ""
        if tag in BLOCK_TAGS or tag in {"td", "th"}:
            yield "\n"

    if "after" in breaks:
        yield None


def parse_finder_html(path: str | Path) -> Iterator[PageRecord]:
    """Yield zero-based pages from the filing's explicit HTML breaks."""
    path = Path(path)
    source = path.read_bytes()
    try:
        # Some filings omit an encoding declaration even though they use UTF-8.
        source.decode("utf-8")
    except UnicodeDecodeError:
        parser = html.HTMLParser(remove_comments=True)
    else:
        parser = html.HTMLParser(encoding="utf-8", remove_comments=True)
    body = html.document_fromstring(source, parser=parser).find("body")

    for element in list(body.iterdescendants()):
        if (
            element.tag in {"ix:header", "ix:hidden", "nav", "noscript", "script", "style", "template"}
            or "hidden" in element.attrib
            or HIDDEN_STYLE.search(element.get("style", ""))
        ):
            element.drop_tree()

    text_parts = []
    tables = {}
    page_number = 0
    for event in chain(_page_events(body), (None,)):
        if isinstance(event, str):
            text_parts.append(event)
            continue
        if isinstance(event, dict):
            tables[str(len(tables) + 1)] = event
            continue

        text = _clean_lines(text_parts)
        if text or tables:
            yield {
                "text": text,
                "table": tables,
                "page_number": page_number,
                "document_name": path.stem,
                "dataset_name": "finder",
            }
            page_number += 1
        text_parts = []
        tables = {}

    if page_number == 0:
        yield {
            "text": "",
            "table": {},
            "page_number": 0,
            "document_name": path.stem,
            "dataset_name": "finder",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="10-K HTML files to parse")
    for path in parser.parse_args().paths:
        for record in parse_finder_html(path):
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
