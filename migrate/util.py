"""Small deterministic helpers shared across the migrate package.

Everything here is intentionally boring and stdlib-only: deterministic JSON
serialization, directory hashing (for the byte-identical determinism test),
and a couple of path helpers. No wall-clock timestamps are produced or
consumed anywhere in this module.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any


def dumps_deterministic(obj: Any) -> str:
    """Serialize obj to JSON with sorted keys and stable formatting.

    Using sort_keys=True and a fixed separator/indent means the same
    logical content always produces the same bytes, which is what the
    determinism (md5) tests rely on.
    """
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def write_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps_deterministic(obj))


def write_jsonl(path: str, rows: list) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=True))
            f.write("\n")


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> list:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def md5_of_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_of_dir(root: str) -> str:
    """Hash the full contents of a directory tree, deterministically.

    Walks the tree with sorted names at every level and folds each file's
    relative path plus its content into a single md5 digest. Two calls
    against byte-identical trees always produce the same digest,
    regardless of filesystem iteration order.
    """
    h = hashlib.md5()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            h.update(rel.replace(os.sep, "/").encode("utf-8"))
            h.update(b"\x00")
            with open(full, "rb") as f:
                h.update(f.read())
            h.update(b"\x00")
    return h.hexdigest()


def safe_remove(path: str) -> None:
    """Best-effort file removal used only by test teardown, never by
    run_demo.py against the sample_output directory."""
    try:
        os.remove(path)
    except OSError:
        pass


def safe_rmtree(path: str) -> None:
    """Best-effort recursive removal used only by test teardown for
    scratch temp directories created by the tests themselves."""
    import shutil

    try:
        shutil.rmtree(path)
    except OSError:
        pass
