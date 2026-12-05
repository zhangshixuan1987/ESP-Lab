import pytest

from esp_lab.case_coverage import case_init_years, require_full_coverage

FEB_AUG = [1980, 1982, 1987, 2015]
CASES = {
    "E3SM-FOSIRL": {"init_years_by_month": {5: None, 11: None}},
    "E3SM-Reanalysis": {"init_years_by_month": {2: FEB_AUG, 5: None, 8: FEB_AUG, 11: None}},
}


def test_case_init_years_lists_sparse_months_and_skips_missing_ones():
    coverage = {2: [1975, 1980, 1987, 2015, 2020], 5: None}
    assert case_init_years(coverage, 2, (1980, 2018)) == [1980, 1987, 2015]
    assert case_init_years(coverage, 5, (1980, 2018)) is None
    assert case_init_years(coverage, 8, (1980, 2018)) == []
    assert case_init_years(None, 8, (1980, 2018)) is None


def test_require_full_coverage_rejects_missing_months_and_sparse_years():
    require_full_coverage(CASES, [5, 11], (1980, 2018), workflow="test")
    with pytest.raises(ValueError, match="E3SM-FOSIRL has no init02 starts.*E3SM-Reanalysis init02 covers only 4"):
        require_full_coverage(CASES, [2], (1980, 2018), workflow="test")


def test_init_years_command_line_round_trip():
    from esp_lab.case_coverage import format_init_years_arg, parse_init_years_arg

    tokens = format_init_years_arg({2: [1980, 1982], 8: [2015]})
    assert tokens == ["2=1980,1982", "8=2015"]
    assert dict(map(parse_init_years_arg, tokens)) == {2: [1980, 1982], 8: [2015]}
    with pytest.raises(ValueError, match="MONTH=YEAR"):
        parse_init_years_arg("1980,1982")
