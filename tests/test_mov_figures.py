"""The 5a figure functions read every outside name from ``ctx`` (no hidden notebook globals)."""

import ast
import builtins
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "workflows" / "modes_of_variability" / "mov_figures.py"
MODULE_NAMES = {"np", "pd", "plt", "xr", "warnings", "mov", "display", "mlines", "ctx", "Mapping", "Any",
                "CONTEXT_NAMES"}


def test_figure_functions_bind_every_outside_name():
    tree = ast.parse(MODULE.read_text())
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "figure_context"):
        assigned, loaded = set(), set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Name):
                (assigned if isinstance(node.ctx, (ast.Store, ast.Del)) else loaded).add(node.id)
            elif isinstance(node, ast.FunctionDef) and node is not fn:
                assigned.add(node.name)
            elif isinstance(node, ast.arg):
                assigned.add(node.arg)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    assigned.add((alias.asname or alias.name).split(".")[0])
        unbound = loaded - assigned - set(dir(builtins)) - MODULE_NAMES
        assert not unbound, f"{fn.name} reads names it never binds: {sorted(unbound)}"
