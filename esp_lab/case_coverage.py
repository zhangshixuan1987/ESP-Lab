"""Start-month coverage of E3SM cases.

Notebook ``E3SM_CASES`` entries may carry ``init_years_by_month``
({month: start years or None}); None (or no entry) means every requested year,
and a month absent from the mapping means the case has no starts for it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence


def case_init_years(
    coverage: Mapping[int, Sequence[int] | None] | None, init_month: int, years: tuple[int, int],
) -> list[int] | None:
    """Start years a case has for ``init_month`` within ``years``.

    ``None`` means every year in ``years``; an empty list means no starts.
    """
    if coverage is None:
        return None
    if int(init_month) not in coverage:
        return []
    listed = coverage[int(init_month)]
    if listed is None:
        return None
    return sorted({int(y) for y in listed if years[0] <= int(y) <= years[1]})


def require_full_coverage(
    cases: Mapping[str, Mapping], init_months: Iterable[int], years: tuple[int, int], *, workflow: str,
) -> None:
    """Fail when a case lacks a start month or covers only some of ``years``.

    For workflows that process one contiguous start-year range per case and
    month (they cannot skip a case's month or use sparse start years).
    """
    span = list(range(int(years[0]), int(years[1]) + 1))
    problems = []
    for name, case in cases.items():
        for month in init_months:
            listed = case_init_years(case.get("init_years_by_month"), month, years)
            if listed == []:
                problems.append(f"{name} has no init{int(month):02d} starts")
            elif listed is not None and listed != span:
                problems.append(f"{name} init{int(month):02d} covers only {len(listed)} of {len(span)} years")
    if problems:
        raise ValueError(
            f"{workflow} needs every start year {years[0]}-{years[1]} for each case and start month: "
            + "; ".join(problems) + ". Remove those months from init_months or those cases from E3SM_CASES."
        )


def sparse_init_years(
    coverage: Mapping[int, Sequence[int] | None] | None, init_months: Iterable[int], years: tuple[int, int],
) -> dict[int, list[int]]:
    """Covered months whose start years are not the whole of ``years`` -> their start years."""
    span = list(range(int(years[0]), int(years[1]) + 1))
    out = {}
    for month in init_months:
        listed = case_init_years(coverage, month, years)
        if listed and listed != span:
            out[int(month)] = listed
    return out


def format_init_years_arg(init_years: Mapping[int, Sequence[int]]) -> list[str]:
    """Command-line tokens ``MONTH=Y1,Y2,...`` for ``--init-years-by-month``."""
    return [f"{int(month)}={','.join(str(int(y)) for y in years)}" for month, years in init_years.items()]


def parse_init_years_arg(token: str) -> tuple[int, list[int]]:
    """Parse one ``MONTH=Y1,Y2,...`` token (argparse ``type``)."""
    month, sep, years = str(token).partition("=")
    try:
        if not sep:
            raise ValueError
        parsed = (int(month), sorted({int(y) for y in years.split(",") if y.strip()}))
    except ValueError:
        raise ValueError(f"Expected MONTH=YEAR,YEAR,... (e.g. 2=1980,1985), got {token!r}") from None
    if not 1 <= parsed[0] <= 12 or not parsed[1]:
        raise ValueError(f"Expected MONTH=YEAR,YEAR,... (e.g. 2=1980,1985), got {token!r}")
    return parsed


__all__ = [
    "case_init_years", "format_init_years_arg", "parse_init_years_arg", "require_full_coverage",
    "sparse_init_years",
]
