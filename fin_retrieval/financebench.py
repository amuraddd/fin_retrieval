"""Download and load the public FinanceBench evaluation set."""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from fin_retrieval.downloads import download

DATA_DIR = Path("data/financebench")
QUESTIONS_FILE = "financebench_merged.jsonl"
DATA_REVISION = "e04404e3a97f69f79c14d42f24981a1c9c3bcd18"
PDF_REVISION = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
QUESTIONS_URL = (
    f"https://huggingface.co/datasets/PatronusAI/financebench/resolve/"
    f"{DATA_REVISION}/{QUESTIONS_FILE}"
)
PDF_BASE = f"https://raw.githubusercontent.com/patronus-ai/financebench/{PDF_REVISION}/pdfs"


def load_questions(path: Path = DATA_DIR / QUESTIONS_FILE) -> list[dict]:
    """Read the pinned release and verify its question IDs and evidence labels."""
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    ids = {row["financebench_id"] for row in rows}
    if len(rows) != 150 or len(ids) != len(rows):
        raise ValueError("Expected 150 questions with distinct FinanceBench IDs")
    for row in rows:
        if not (row["question"] and row["answer"] and row["evidence"]):
            raise ValueError(f"Incomplete question {row['financebench_id']}")
        for evidence in row["evidence"]:
            page = evidence["evidence_page_num"]
            if type(page) is not int or page < 0:
                raise ValueError(f"Invalid page label for {row['financebench_id']}")
    return rows


def validate_pdf(path: Path) -> None:
    with path.open("rb") as source:
        if source.read(5) != b"%PDF-":
            raise ValueError(f"Expected a PDF at {path}")
        source.seek(max(0, path.stat().st_size - 1024))
        if not source.read().rstrip().endswith(b"%%EOF"):
            raise ValueError(f"Incomplete PDF at {path}")


def download_pdfs(rows: list[dict], folder: Path) -> int:
    names = {row["doc_name"] for row in rows}
    names.update(evidence["doc_name"] for row in rows for evidence in row["evidence"])
    filenames = []
    for name in sorted(names):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid FinanceBench document name {name!r}")
        filenames.append(f"{name}.pdf")

    failures = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        downloads = {
            filename: pool.submit(
                download, f"{PDF_BASE}/{quote(filename)}", folder / filename, validate_pdf
            )
            for filename in filenames
        }
        for filename, result in downloads.items():
            try:
                result.result()
            except (OSError, ValueError) as error:
                failures.append(f"{filename}: {error}")
    if failures:
        raise ValueError("Failed to download FinanceBench PDFs:\n" + "\n".join(failures))
    return len(filenames)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--questions-only", action="store_true")
    args = parser.parse_args()

    questions = args.data_dir / QUESTIONS_FILE
    try:
        download(QUESTIONS_URL, questions, load_questions)
        rows = load_questions(questions)
        print(f"Verified {len(rows)} FinanceBench questions in {questions}", flush=True)
        if not args.questions_only:
            folder = args.data_dir / "pdfs"
            count = download_pdfs(rows, folder)
            print(f"Verified {count} FinanceBench PDFs in {folder}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FinanceBench setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
