"""Automated check of the studio's code standards."""

from __future__ import annotations

import ast
import io
from pathlib import Path
import tokenize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN: dict[str, set[str]] = {
    "sim": {"torch", "transformers", "anthropic", "pygame"},
    "ai": {"pygame"},
}


def imported_modules(source: str) -> set[str]:
    """Collects the top-level names of all imported packages."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_file_length_comments_docstrings_and_layer_isolation() -> None:
    """Verifies the 250-line cap, no inline comments, docstrings and layer imports."""
    files = sorted(PROJECT_ROOT.rglob("*.py"))
    assert len(files) >= 15
    for path in files:
        source = path.read_text(encoding="utf-8")
        assert len(source.splitlines()) <= 250, f"{path.name} is longer than 250 lines"
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        assert not [t for t in tokens if t.type == tokenize.COMMENT], f"comment in {path.name}"
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                assert ast.get_docstring(node), f"missing docstring in {path.name}: {node}"
        for layer in path.relative_to(PROJECT_ROOT).parts:
            assert not FORBIDDEN.get(layer, set()) & imported_modules(source), path.name
