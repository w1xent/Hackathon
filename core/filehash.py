"""File content fingerprints shared by parsing, storage and export."""

from hashlib import file_digest
from os import fstat, stat_result
from pathlib import Path


def _file_state(stat: stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        before = fstat(stream.fileno())
        digest = file_digest(stream, "sha256")
        # Windows can report creation time for path.stat() and change time for fstat().
        # Reopen the path to check that it still points to the same unchanged file.
        with path.open("rb") as current:
            after = fstat(current.fileno())
        if _file_state(before) != _file_state(after):
            raise OSError(f"File changed while computing SHA-256: {path}")
    return digest.hexdigest()
