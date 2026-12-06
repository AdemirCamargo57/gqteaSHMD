"""Atomic file writes and JSON helpers."""

from __future__ import annotations

import errno
import json
import os
import re
from pathlib import Path
from typing import Any

# the temporary name write_bytes_atomic gives `<name>`: `.<name>.<pid>.tmp`
ATOMIC_TEMPORARY = re.compile(r"\..+\.\d+\.tmp")


def fsync_path(path: Path) -> None:
    """Flush a file, or a directory's entries (a rename or a new file in it), to the disk.

    Some file systems refuse fsync on a directory (EINVAL or ENOTSUP); there it is skipped.
    """
    path = Path(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:
        if not (path.is_dir() and exc.errno in (errno.EINVAL, errno.ENOTSUP)):
            raise
    finally:
        os.close(fd)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write `data` to `path` so that readers never see a partially written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_text_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` so that readers never see a partially written file."""
    write_bytes_atomic(path, text.encode("utf-8"))


def write_json_atomic(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
