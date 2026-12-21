"""Workflow notebooks are committed as clean templates.

Saved outputs go stale as the code changes and can carry local paths, so the
driver notebooks in jupyter/ are kept without outputs or execution counts.
Clear them before committing (Jupyter: "Clear All Outputs"; or
``jupyter nbconvert --clear-output --inplace jupyter/<notebook>.ipynb``).
Executed copies belong in the run folders and figures in the gallery.
"""
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).parents[1] / "jupyter").glob("*.ipynb"))


def test_workflow_notebooks_are_found():
    assert len(NOTEBOOKS) > 20


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_workflow_notebook_has_no_saved_outputs(path):
    cells = json.loads(path.read_text())["cells"]
    dirty = [
        i for i, cell in enumerate(cells)
        if cell["cell_type"] == "code"
        and (cell.get("outputs") or cell.get("execution_count") is not None)
    ]
    assert not dirty, f"{path.name}: clear outputs of code cells {dirty}"
