from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any, Optional


def optional_import(module_name: str):
    if importlib.util.find_spec(module_name) is None:
        return None
    return importlib.import_module(module_name)


def ensure_dependency(module: Optional[Any], name: str) -> None:
    if module is None:
        raise RuntimeError(f"Missing dependency: {name}. Please install it and retry.")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_label(label: str) -> str:
    return label.strip().lower().replace(" ", "_")
