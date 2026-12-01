"""Download the FinDER annotations and 10-K corpus from Hugging Face."""

import argparse
import hashlib
import sys
from pathlib import Path

from fin_retrieval.downloads import download

DATA_DIR = Path("data/finder")
REVISION = "c235f64c61f62401a46de2e2b4fc24a480f32a27"
BASE_URL = f"https://huggingface.co/datasets/kmsk99/FinDER/resolve/{REVISION}"
QUESTIONS_FILE = "data/train-00000-of-00001.parquet"
CORPUS_FILE = "10-k.zip"
CHECKSUMS = {
    QUESTIONS_FILE: "213395beb38a075dcc7b23f8e213ccbd2768df0f5c615479c33e10ce8cc267f1",
    CORPUS_FILE: "4e1bff2b5e37ba3429d3ddb8a15d447c7903d4fafd59a4efdbefba08a2036aa0",
}


def download_release_file(filename: str, data_dir: Path) -> Path:
    def validate(path: Path) -> None:
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        if checksum != CHECKSUMS[filename]:
            raise ValueError(f"SHA-256 checksum mismatch for {filename}")

    path = data_dir / filename
    download(f"{BASE_URL}/{filename}", path, validate)
    return path


def load_questions(path: Path = DATA_DIR / QUESTIONS_FILE) -> list[dict]:
    """Load the release's query, evidence, and answer records using PyArrow."""
    from pyarrow.parquet import read_table

    return read_table(path).to_pylist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--questions-only", action="store_true")
    args = parser.parse_args()

    try:
        print(f"Verified FinDER annotations in {download_release_file(QUESTIONS_FILE, args.data_dir)}")
        if not args.questions_only:
            print(f"Verified FinDER corpus in {download_release_file(CORPUS_FILE, args.data_dir)}")
    except (OSError, ValueError) as error:
        print(f"FinDER setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
