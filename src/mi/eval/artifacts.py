"""Guard eval artifacts under the configured external data root."""

from __future__ import annotations

from pathlib import Path

import yaml

from mi.llm.sandbox import append_private, data_root, private_dir, read_private, write_private
from mi.llm.secrets import redact


def output_dir(path: str | Path) -> tuple[Path, tuple[str, ...], Path]:
    """Resolve an eval output directory beneath MI_DATA_ROOT and create it safely.

    Relative paths are placed beneath ``MI_DATA_ROOT/eval``. Absolute paths must
    already be beneath MI_DATA_ROOT. Symlinked components are refused.
    """
    root = data_root()
    path = Path(path)
    if path.is_absolute():
        if any(part in {".", ".."} for part in path.parts) or not path.is_relative_to(root):
            raise ValueError(f"eval output {path} must be inside MI_DATA_ROOT ({root})")
        parts = path.relative_to(root).parts
        if not parts:
            raise ValueError("eval output directory cannot be MI_DATA_ROOT itself")
    else:
        if path == Path("."):
            parts = ("eval",)
        elif any(part in {"", ".", ".."} for part in path.parts):
            raise ValueError("eval output path must not contain dot components")
        else:
            parts = ("eval", *path.parts)
    directory = private_dir(root, *parts)
    return root, parts, directory


def output_path(path: str | Path) -> Path:
    """Resolve a guarded eval file path, applying the relative ``eval/`` prefix."""
    path = Path(path)
    if not path.name or path.name in {".", ".."}:
        raise ValueError("eval output must name a file")
    _, _, directory = output_dir(path.parent)
    return directory / path.name


def write_output(directory: Path, name: str, text: str) -> None:
    root = data_root()
    destination = output_path(directory / name)
    relpath = str(destination.relative_to(root))
    _protect_frozen_destination(root, relpath)
    write_private(root, relpath, redact(text))  # Q9b: never persist key-shaped strings


def append_output(directory: Path, name: str, text: str) -> None:
    root = data_root()
    destination = output_path(directory / name)
    relpath = str(destination.relative_to(root))
    _protect_frozen_destination(root, relpath)
    with append_private(root, relpath) as fh:
        fh.write(redact(text).encode("utf-8"))  # Q9b: never persist key-shaped strings


def _protect_frozen_destination(root: Path, relpath: str) -> None:
    """Check existing content before either replacement or append, without following links."""
    text = read_private(root, relpath)
    if text is None:
        return
    try:
        if Path(relpath).suffix.lower() in {".jsonl", ".ndjson"}:
            import json

            first = next((line for line in text.splitlines() if line.strip()), "{}")
            raw = json.loads(first)
        else:
            raw = yaml.safe_load(text)
    except (ValueError, yaml.YAMLError):
        return
    if isinstance(raw, dict) and raw.get("frozen") is True:
        raise ValueError(f"frozen gold set already exists: {root / relpath}")
