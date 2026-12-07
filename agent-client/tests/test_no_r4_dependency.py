"""The standalone distribution never imports R4 or UMRS server internals."""

import ast
from pathlib import Path


def test_source_imports_only_standalone_dependencies():
    source = Path(__file__).parents[1] / "src" / "umrs_mcp"
    imported = set()
    for path in source.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported.add(node.module.split(".")[0])
    assert not imported & {"r4", "r4_contracts", "r4_mcp", "umrs", "gateway"}
