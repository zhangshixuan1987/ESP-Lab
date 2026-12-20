#!/usr/bin/env python3
"""Execute a workflow notebook with its "change one line" settings overridden.

Workflow notebooks select what they run with plain assignments in their setup
cell (``field = "TS"``, ``HEMISPHERE = "NH"``). ``--set NAME=VALUE`` replaces the
first uncommented ``NAME = ...`` statement of the notebook, all of its lines, with
``NAME = VALUE`` (VALUE is a Python literal; a bare word is quoted), so batch jobs can run every field
without editing the committed notebook. The executed copy is written to
``--output``; the source notebook is left untouched.

Example::

    python scripts/execute_notebook.py jupyter/1d_atm_leadtime_prob_skill_map.ipynb \\
        --set field=PSL --output $SCRATCH/1d_atm_PSL.ipynb
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

import nbformat


def _literal(value: str) -> str:
    try:
        ast.literal_eval(value)
        return value
    except (ValueError, SyntaxError):
        return repr(value)


def _assignment_spans(source: str) -> list[tuple[str, int, int]] | None:
    """(name, first line, last line), 0-based, of every simple ``NAME = ...`` in ``source``.

    IPython magic and shell lines are blanked first so the cell parses with its
    line numbers intact. Returns None if the cell still is not valid Python.
    """
    lines = [
        "" if line.lstrip().startswith(("%", "!")) else line
        for line in source.splitlines()
    ]
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return None
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target = node.target
        else:
            continue
        if isinstance(target, ast.Name):
            spans.append((target.id, node.lineno - 1, node.end_lineno - 1))
    return sorted(spans, key=lambda span: span[1])


def apply_overrides(notebook, overrides: dict[str, str]) -> None:
    """Replace the first uncommented assignment of each name; raise if one is missing.

    The whole statement is replaced, however many lines it spans (a multiline
    dictionary such as ``REGIONS = {...}`` included), so the executed copy stays
    valid Python.
    """
    remaining = dict(overrides)
    for cell in notebook.cells:
        if cell.cell_type != "code" or not remaining:
            continue
        lines = cell.source.splitlines()
        spans = _assignment_spans(cell.source)
        replacements = []
        for name in list(remaining):
            if spans is not None:
                span = next(((first, last) for target, first, last in spans if target == name), None)
            else:
                # Cell is not plain Python: rewrite a one-line assignment only.
                span = None
                for i, line in enumerate(lines):
                    if re.match(rf"^\s*{re.escape(name)}\s*=(?!=)", line):
                        try:
                            ast.parse(line.strip())
                        except SyntaxError:
                            raise ValueError(
                                f"Cannot safely override {name!r}: its assignment spans several lines "
                                "in a cell that does not parse as Python"
                            ) from None
                        span = (i, i)
                        break
            if span is not None:
                replacements.append((span, name, _literal(remaining.pop(name))))
        for (first, last), name, value in sorted(replacements, reverse=True):
            indent = re.match(r"^\s*", lines[first]).group(0)
            lines[first:last + 1] = [f"{indent}{name} = {value}"]
        cell.source = "\n".join(lines)
    if remaining:
        raise ValueError(f"No assignment found for {sorted(remaining)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--output", type=Path, required=True, help="Executed notebook to write")
    parser.add_argument("--timeout", type=int, default=7200, help="Per-cell timeout in seconds")
    parser.add_argument("--kernel", default="python3")
    args = parser.parse_args(argv)

    overrides = {}
    for item in args.overrides:
        name, sep, value = item.partition("=")
        if not sep or not name.isidentifier():
            parser.error(f"--set expects NAME=VALUE, got {item!r}")
        overrides[name] = value

    if args.output.resolve() == args.notebook.resolve():
        parser.error("--output must differ from the source notebook, which is never overwritten")

    from nbconvert.preprocessors import ExecutePreprocessor

    notebook = nbformat.read(args.notebook, as_version=4)
    apply_overrides(notebook, overrides)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    executor = ExecutePreprocessor(timeout=args.timeout, kernel_name=args.kernel)
    try:
        executor.preprocess(notebook, {"metadata": {"path": str(args.notebook.resolve().parent)}})
    finally:
        nbformat.write(notebook, args.output)
    print(f"Executed {args.notebook} with {overrides or 'defaults'} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
