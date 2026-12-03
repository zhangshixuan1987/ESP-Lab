import nbformat
import pytest

from scripts.execute_notebook import apply_overrides


def test_overrides_rewrite_the_active_assignment_only():
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell('#field = "TREFHT"\nfield = "TS"  # active\nfield == 1\nHEMISPHERE = "NH"')]
    apply_overrides(nb, {"field": "PSL", "HEMISPHERE": "'SH'"})
    assert nb.cells[0].source.splitlines() == ['#field = "TREFHT"', "field = 'PSL'", "field == 1", "HEMISPHERE = 'SH'"]
    with pytest.raises(ValueError):
        apply_overrides(nb, {"missing": "1"})
