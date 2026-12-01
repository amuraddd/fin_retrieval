"""File downloads shared by benchmark setup commands."""
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile


def download(url, path, validate):
    try:
        validate(path)
        return
    except (OSError, ValueError, KeyError, TypeError):
        pass

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        result = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location",
             "--retry", "2", "--connect-timeout", "15", "--max-time", "120",
             "--output", str(staged), url],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise OSError(result.stderr.strip() or f"curl exited with {result.returncode}")
        validate(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
