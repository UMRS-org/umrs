"""R4's venue gate keeps every import ahead of its definitions (E402)."""

import ast
import inspect

import umrs_r4.venues.frontend_service as frontend_service


def test_venue_gate_module_has_no_import_after_a_definition():
    body = ast.parse(inspect.getsource(frontend_service)).body
    first_def = next(
        i for i, node in enumerate(body) if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    )
    late = [
        node.lineno for node in body[first_def:] if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert late == []
