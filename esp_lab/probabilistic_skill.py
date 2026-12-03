"""Ensemble-quality and probabilistic skill scores for seasonal S2D hindcasts.

The 1a (ACC) and 1b (nRMSE) notebooks score the ensemble mean; these scores use
the whole member distribution. Inputs, per source and start month:

    F : (Y, L, M, lat, lon)  member anomalies (lead-dependent drift removed), NaN = missing member
    O : (Y, L, lat, lon)     observed anomalies at the same verification season

Conventions (adapted from the weekly S2S workflow in genesis-daices to seasonal S2D):

* Drift: the fixed lead-dependent climatology of the 1a prepared caches. With
  ``detrend`` the linear trend in start year of the *ensemble mean* is removed from
  every member (and the observed trend from the observations), so the member spread
  is unchanged and the ensemble-mean ACC equals the 1a ACC.
* Terciles are leave-one-year-out (LOYO) and rank based, against the system's own
  hindcast climate: a member is "below normal" when fewer than 1/3 of the members of
  the other start years lie below it, the observation likewise against the other
  years' observations. Ties count one half (sea ice and snow have many equal values).
* Fair scores (Ferro et al. 2008; Ferro 2014) remove the ensemble-size dependence,
  so 10-member E3SM and 20-member CESM-SMYLE compare fairly.
* spread/RMSE: ``E[(mean F - O)^2] = (1 + 1/M) s^2`` for a reliable ensemble
  (Leutbecher and Palmer 2008), ``s^2`` the ddof = 1 member variance.
* ROC area (Mason and Graham 2002) measures discrimination only; ROCSS = 2A - 1.
  Unlike the fair scores it depends on ensemble size: M members give only M + 1
  probability levels, so a 10-member ROC area is biased low against a 20-member
  one. A system can therefore be rescored on random ``size``-member subsets
  (:func:`member_subsets`); its scores then carry a ``subset`` dimension, and every
  summary below pools cases over subsets (RPSS, CRPSS, spread) or averages the
  per-subset ROC areas.
"""

from __future__ import annotations

import warnings
from typing import Callable, Mapping, Sequence

import numpy as np
import xarray as xr

FORECAST_DIMS = ("Y", "L", "M", "lat", "lon")
SUBSET_DIM = "subset"
OBSERVATION_DIMS = ("Y", "L", "lat", "lon")
TERCILE_EVENTS = ("below", "above")


# ---------------------------------------------------------------- inputs
def init_years(values) -> np.ndarray:
    """Start years from a ``Y`` coordinate of ints, init tags ("1980050100"), or datetimes."""
    out = []
    for value in np.asarray(values).ravel():
        if hasattr(value, "year"):
            out.append(int(value.year))
        elif isinstance(value, (int, np.integer)):
            out.append(int(value))
        elif isinstance(value, np.datetime64):
            out.append(int(np.datetime_as_string(value, unit="Y")))
        else:
            out.append(int(str(value)[:4]))
    return np.asarray(out, dtype=int)


def align_observations_to_hindcast(
    obs: xr.DataArray,
    time: xr.DataArray,
    *,
    climatology_years: tuple[int, int] | None = None,
    is_anomaly: bool = False,
) -> xr.DataArray:
    """Observed seasonal values on the hindcast's (Y, L) verification seasons.

    ``obs`` is a seasonal-mean series (``time``, ...) stamped at the centre month
    of each 3-month season; ``time`` is the hindcast verification time (Y, L).
    Pairing follows :func:`esp_lab.stats.compute_skill_seasonal`: per lead, the
    observation with the same calendar month and year. Without ``is_anomaly``
    the calendar-month mean over ``climatology_years`` is removed. Missing
    seasons are NaN.
    """
    if not is_anomaly and climatology_years is None:
        raise ValueError("climatology_years is required unless is_anomaly=True")
    time = time.transpose("Y", "L")
    obs_year = obs["time"].dt.year.values
    obs_month = obs["time"].dt.month.values
    leads = []
    for i in range(time.sizes["L"]):
        lead_time = time.isel(L=i)
        months = np.unique(lead_time.dt.month.values)
        if months.size != 1:
            raise ValueError(f"lead {i} verifies in several calendar months {months.tolist()}")
        same = obs.isel(time=np.flatnonzero(obs_month == months[0]))
        years = obs_year[obs_month == months[0]]
        if not is_anomaly:
            c0, c1 = map(int, climatology_years)
            in_clim = (years >= c0) & (years <= c1)
            if not in_clim.any():
                raise ValueError(f"no observations in {c0}-{c1} for month {months[0]}")
            same = same - same.isel(time=np.flatnonzero(in_clim)).mean("time")
        same = same.assign_coords(time=years).groupby("time").mean("time")
        lead = same.reindex(time=lead_time.dt.year.values).rename(time="Y")
        leads.append(lead.assign_coords(Y=time["Y"].values))
    out = xr.concat(leads, dim=time["L"]).transpose("Y", "L", ...)
    return out.rename(obs.name)


def linear_detrend(da: xr.DataArray, x: np.ndarray, dim: str = "Y", min_samples: int = 3) -> xr.DataArray:
    """Residual from a least-squares line in ``x`` along ``dim`` (NaN-aware, per point).

    Points with fewer than ``min_samples`` valid values are NaN. The residual has
    zero mean over the valid samples, so the anomaly baseline is irrelevant.
    """
    x = xr.DataArray(np.asarray(x, dtype="f8"), dims=dim)
    valid = da.notnull()
    n = valid.sum(dim)
    xv = x.where(valid)
    xm = xv.sum(dim) / n
    ym = da.sum(dim, skipna=True) / n
    dx = xv - xm
    slope = (dx * (da - ym)).sum(dim, skipna=True) / (dx**2).sum(dim, skipna=True)
    slope = slope.where(np.isfinite(slope), 0.0)
    resid = da - ym - slope * (x - xm)
    return resid.where(n >= min_samples).transpose(*da.dims)


def detrend_ensemble(F: xr.DataArray, O: xr.DataArray, x: np.ndarray | None = None, min_samples: int = 3):
    """Remove the ensemble-mean linear trend from every member and the observed trend from ``O``.

    Both are fitted over the start years where the forecast and the observation
    exist, so the model and observed climates use the same sample. The member
    spread is unchanged; the ensemble-mean ACC equals that of per-member
    detrending (as in :func:`esp_lab.stats.compute_skill_seasonal`).
    """
    if x is None:
        x = init_years(F["Y"].values)
    fbar = F.mean("M", skipna=True)
    common = fbar.notnull() & O.notnull()
    F, O, fbar = F.where(common), O.where(common), fbar.where(common)
    trend_f = fbar - linear_detrend(fbar, x, min_samples=min_samples)
    Fa = (F - trend_f).transpose(*F.dims)
    Oa = linear_detrend(O, x, min_samples=min_samples)
    return Fa, Oa


def distinct_count(da: xr.DataArray, dim: str = "Y") -> xr.DataArray:
    """Number of distinct finite values along ``dim`` (few values cannot form terciles)."""
    values = np.moveaxis(da.values.astype("f8"), da.get_axis_num(dim), -1)
    values = np.sort(np.where(np.isfinite(values), values, np.inf), axis=-1)
    finite = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        step = np.diff(values, axis=-1) > 0
    new = np.concatenate([finite[..., :1], step & finite[..., 1:]], axis=-1)
    dims = tuple(d for d in da.dims if d != dim)
    return xr.DataArray(new.sum(-1), dims=dims, coords={d: da[d] for d in dims if d in da.coords})


def member_subsets(n_members: int, size: int, n_subsets: int, seed: int = 0) -> list[np.ndarray]:
    """``n_subsets`` distinct random ``size``-member index sets (sorted), reproducible with ``seed``."""
    if not 2 <= int(size) < int(n_members):
        raise ValueError(f"subset size must be between 2 and {n_members - 1}, got {size}")
    rng = np.random.default_rng(seed)
    draws: dict[tuple, np.ndarray] = {}
    while len(draws) < int(n_subsets):
        idx = np.sort(rng.choice(int(n_members), int(size), replace=False))
        draws.setdefault(tuple(idx), idx)
    return list(draws.values())


def _pool_dims(data, dims) -> tuple:
    """``dims`` plus the subset dimension when present (cases are pooled over subsets)."""
    return tuple(dims) + ((SUBSET_DIM,) if SUBSET_DIM in data.dims and SUBSET_DIM not in dims else ())


# ---------------------------------------------------------------- spread / RMSE
def spread_error_terms(Fa: xr.DataArray, Oa: xr.DataArray) -> xr.Dataset:
    """Per-year terms whose means give the spread/error consistency: ``s2``, ``se``, ``total_var``, ``n_members``."""
    M = Fa.notnull().sum("M")
    s2 = Fa.var("M", ddof=1, skipna=True).where(M >= 2)
    se = (Fa.mean("M", skipna=True) - Oa) ** 2
    total_var = (1 + 1 / M) * s2
    return xr.Dataset({"s2": s2, "se": se, "total_var": total_var, "n_members": M})


def spread_rmse_ratio(terms: xr.Dataset, dims=("Y",), weights=None) -> xr.Dataset:
    """``spread``, ``rmse`` and ``ratio = sqrt(mean total_var / mean se)`` (1 reliable, < 1 under-dispersive).

    Variances are averaged first and the root taken last; for an area value pass
    ``dims=("Y", "lat", "lon")`` and cos-latitude ``weights``.
    """
    t = terms[["s2", "se", "total_var"]]
    t = t.where(t["total_var"].notnull() & t["se"].notnull())
    if weights is not None:
        t = t.weighted(weights.fillna(0))
    m = t.mean(dims, skipna=True)
    return xr.Dataset({"spread": np.sqrt(m["s2"]), "rmse": np.sqrt(m["se"]),
                       "ratio": np.sqrt(m["total_var"] / m["se"])})


# ---------------------------------------------------------------- rank histogram
def verification_rank(Fa: xr.DataArray, Oa: xr.DataArray, seed: int = 0) -> xr.DataArray:
    """Rank (0..M) of the observation among the members; NaN unless every member is valid.

    Ties are broken at random with a fixed ``seed``.
    """
    rng = np.random.default_rng(seed)
    F_ = Fa.transpose("M", *Oa.dims).values.astype("f8")
    O_ = Oa.values.astype("f8")
    full = np.isfinite(F_).all(0) & np.isfinite(O_)
    below = (F_ < O_).sum(0)
    ties = (F_ == O_).sum(0)
    rank = below + np.floor(rng.random(O_.shape) * (ties + 1))
    return xr.DataArray(np.where(full, rank, np.nan), dims=Oa.dims, coords=Oa.coords, name="obs_rank")


def rank_histogram(rank: xr.DataArray, n_members: int, weights=None) -> np.ndarray:
    """Weighted counts of the observation's rank (``n_members + 1`` bins)."""
    r = rank.values.ravel()
    w = (np.ones_like(r) if weights is None
         else np.broadcast_to(xr.DataArray(weights).broadcast_like(rank).values, rank.shape).ravel())
    ok = np.isfinite(r) & np.isfinite(w)
    return np.bincount(r[ok].astype(int), weights=w[ok], minlength=int(n_members) + 1)


# ---------------------------------------------------------------- CRPS (sorted members, no pair array)
def _fair_crps_np(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Fair CRPS of ensembles along axis 0 (NaN = missing member) against ``obs``."""
    x = np.sort(ens, axis=0)
    valid = np.isfinite(x)
    m = valid.sum(0).astype("f8")
    k = np.arange(1, x.shape[0] + 1, dtype="f8").reshape((-1,) + (1,) * (x.ndim - 1))
    pair = np.where(valid, (2 * k - m - 1) * x, 0.0).sum(0)
    term1 = np.where(valid, np.abs(x - obs), 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = term1 / m - pair / (m * (m - 1))
    return np.where((m >= 2) & np.isfinite(obs), out, np.nan)


def fair_crps(Fa: xr.DataArray, Oa: xr.DataArray) -> xr.DataArray:
    """Fair CRPS (Ferro 2014) per year, lead and point, one lead at a time."""
    Ot = Oa.transpose("Y", "L", ...)
    Ft = Fa.transpose("M", "Y", "L", ...)
    out = np.full(Ot.shape, np.nan)
    for i in range(Ot.sizes["L"]):
        out[:, i] = _fair_crps_np(Ft.isel(L=i).values.astype("f8"), Ot.isel(L=i).values.astype("f8"))
    return xr.DataArray(out, dims=Ot.dims, coords=Ot.coords, name="crps")


def crps_clim(Oa: xr.DataArray) -> xr.DataArray:
    """Fair CRPS of the LOYO climatological ensemble (the other start years' observations)."""
    Ot = Oa.transpose("Y", "L", ...)
    v = Ot.values.astype("f8")
    out = np.full(v.shape, np.nan)
    for y in range(v.shape[0]):
        out[y] = _fair_crps_np(np.delete(v, y, axis=0), v[y])
    return xr.DataArray(out, dims=Ot.dims, coords=Ot.coords, name="crps_clim")


def skill_score(score: xr.DataArray, ref: xr.DataArray, dims=("Y",), weights=None) -> xr.DataArray:
    """``1 - mean score / mean ref`` over ``dims`` (CRPSS, RPSS) on the cases where both exist."""
    ok = score.notnull() & ref.notnull()
    a, b = score.where(ok), ref.where(ok)
    if weights is not None:
        a, b = a.weighted(weights.fillna(0)), b.weighted(weights.fillna(0))
    return 1 - a.mean(dims, skipna=True) / b.mean(dims, skipna=True)


# ---------------------------------------------------------------- terciles
def _ranks(values: np.ndarray, axis: int):
    """Values strictly below and equal to each value along ``axis`` (NaN must be +inf already)."""
    from scipy.stats import rankdata

    rmin = rankdata(values, method="min", axis=axis)
    rmax = rankdata(values, method="max", axis=axis)
    return rmin - 1, rmax - rmin + 1


def tercile_scores(Fa: xr.DataArray, Oa: xr.DataArray) -> xr.Dataset:
    """LOYO rank-based tercile probabilities and fair RPS per year, lead and point.

    Returns ``p_below``, ``p_above`` (fraction of valid members), ``o_below``,
    ``o_above`` (0/1), ``rps`` (fair, Ferro et al. 2008) and ``rps_clim``
    (climatological probabilities 1/3 each). The position of a value in the
    other years' sample counts ties as one half.
    """
    Ft = Fa.transpose("Y", "M", "L", "lat", "lon")
    Ot = Oa.transpose("Y", "L", "lat", "lon")
    ny, nm, nl = Ft.sizes["Y"], Ft.sizes["M"], Ft.sizes["L"]
    sp = (Ot.sizes["lat"], Ot.sizes["lon"])
    names = ("p_below", "p_above", "o_below", "o_above", "rps", "rps_clim")
    out = {k: np.full((ny, nl) + sp, np.nan) for k in names}
    for i in range(nl):
        f = Ft.isel(L=i).values.astype("f8").reshape(ny, nm, -1)
        o = Ot.isel(L=i).values.astype("f8").reshape(ny, -1)
        fv, ov = np.isfinite(f), np.isfinite(o)
        m_y = fv.sum(1)
        n_other_f = m_y.sum(0)[None] - m_y
        fx = np.where(fv, f, np.inf)
        less_all, eq_all = (a.reshape(ny, nm, -1) for a in _ranks(fx.reshape(ny * nm, -1), 0))
        less_own, eq_own = _ranks(fx, 1)
        ox = np.where(ov, o, np.inf)
        less_o, eq_o = _ranks(ox, 0)
        n_other_o = ov.sum(0)[None] - 1
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = ((less_all - less_own) + 0.5 * (eq_all - eq_own)) / n_other_f[:, None]
            pb = np.where(fv, frac < 1 / 3, False).sum(1) / m_y
            pa = np.where(fv, frac > 2 / 3, False).sum(1) / m_y
            fo = (less_o + 0.5 * (eq_o - 1)) / n_other_o
            ob, oa = (fo < 1 / 3).astype("f8"), (fo > 2 / 3).astype("f8")
            cf1, cf2 = pb, 1 - pa
            co1, co2 = ob, 1 - oa
            rps = ((cf1 - co1) ** 2 - cf1 * (1 - cf1) / (m_y - 1)
                   + (cf2 - co2) ** 2 - cf2 * (1 - cf2) / (m_y - 1))
        rps_c = (1 / 3 - co1) ** 2 + (2 / 3 - co2) ** 2
        ok = (m_y >= 2) & ov & (n_other_o >= 3) & (n_other_f >= 3)
        for k, v in zip(names, (pb, pa, ob, oa, rps, rps_c)):
            out[k][:, i] = np.where(ok, v, np.nan).reshape((ny,) + sp)
    coords = {d: Ot[d] for d in Ot.dims}
    return xr.Dataset({k: (Ot.dims, v) for k, v in out.items()}, coords=coords)


def reliability_counts(prob: xr.DataArray, obs: xr.DataArray, edges: Sequence[float], weights=None):
    """Per probability bin: weighted case count, mean forecast probability, observed frequency."""
    p = prob.values.ravel()
    o = obs.values.ravel()
    w = (np.ones_like(p) if weights is None
         else np.broadcast_to(xr.DataArray(weights).broadcast_like(prob).values, prob.shape).ravel())
    ok = np.isfinite(p) & np.isfinite(o) & np.isfinite(w)
    p, o, w = p[ok], o[ok], w[ok]
    edges = np.asarray(edges, dtype="f8")
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    n = np.bincount(idx, weights=w, minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pm = np.bincount(idx, weights=w * p, minlength=len(edges) - 1) / n
        of = np.bincount(idx, weights=w * o, minlength=len(edges) - 1) / n
    return n, pm, of


# ---------------------------------------------------------------- ROC
def roc_area_map(prob: xr.DataArray, obs: xr.DataArray, dim: str = "Y") -> xr.Dataset:
    """Per-point ROC area of a binary event over ``dim`` (Mann-Whitney) and a one-sided p-value.

    ``pval`` tests A > 1/2 with the tie-corrected normal approximation. Points
    with fewer than 2 events or 2 non-events are NaN.
    """
    from scipy.stats import norm, rankdata

    p, o = xr.broadcast(prob, obs)
    ax = p.dims.index(dim)
    pv = np.moveaxis(p.values.astype("f8"), ax, 0)
    ov = np.moveaxis(o.values.astype("f8"), ax, 0)
    ok = np.isfinite(pv) & np.isfinite(ov)
    x = np.where(ok, pv, np.inf)
    rmin, rmax = rankdata(x, method="min", axis=0), rankdata(x, method="max", axis=0)
    rank = 0.5 * (rmin + rmax)
    ev = ok & (ov > 0.5)
    n1, n = ev.sum(0).astype("f8"), ok.sum(0).astype("f8")
    n0 = n - n1
    u = np.where(ev, rank, 0.0).sum(0) - n1 * (n1 + 1) / 2
    ties = np.where(ok, (rmax - rmin + 1) ** 2 - 1, 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        area = u / (n1 * n0)
        var = n1 * n0 / 12 * ((n + 1) - ties / (n * (n - 1)))
        z = (u - n1 * n0 / 2) / np.sqrt(var)
    pval = np.where(var > 0, norm.sf(z), 1.0)
    bad = (n1 < 2) | (n0 < 2)
    dims = tuple(d for d in p.dims if d != dim)
    coords = {d: p[d] for d in dims if d in p.coords}
    return xr.Dataset({"roc_area": (dims, np.where(bad, np.nan, area)),
                       "pval": (dims, np.where(bad, np.nan, pval))}, coords=coords)


def roc_area_pooled(prob: xr.DataArray, obs: xr.DataArray, dims=("Y", "lat", "lon"), weights=None) -> xr.DataArray:
    """ROC area of a binary event pooled over ``dims`` (weighted cases), per remaining coordinate.

    Cases are grouped by their exact forecast probability, so ensembles of any
    size (10 and 20 members) give the exact area.
    """
    p, o = xr.broadcast(prob, obs)
    w = xr.ones_like(p) if weights is None else xr.broadcast(xr.DataArray(weights), p)[0]
    keep = [d for d in p.dims if d not in dims]
    nkeep = int(np.prod([p.sizes[d] for d in keep])) if keep else 1

    def stack(a):
        return a.transpose(*keep, *dims).values.reshape(nkeep, -1)

    pv, ov, wv = stack(p), stack(o), stack(w)
    out = np.full(nkeep, np.nan)
    for k in range(nkeep):
        ok = np.isfinite(pv[k]) & np.isfinite(ov[k]) & np.isfinite(wv[k]) & (wv[k] > 0)
        if not ok.any():
            continue
        levels, inv = np.unique(np.round(pv[k][ok], 12), return_inverse=True)
        e = ov[k][ok] > 0.5
        wk = wv[k][ok]
        h = np.bincount(inv[e], weights=wk[e], minlength=levels.size)
        f = np.bincount(inv[~e], weights=wk[~e], minlength=levels.size)
        above = np.cumsum(h[::-1])[::-1] - h
        if h.sum() > 0 and f.sum() > 0:
            out[k] = float((f * (above + 0.5 * h)).sum() / (h.sum() * f.sum()))
    shape = tuple(p.sizes[d] for d in keep)
    return xr.DataArray(out.reshape(shape), dims=keep, coords={d: p[d] for d in keep if d in p.coords},
                        name="roc_area")


# ---------------------------------------------------------------- resampling
def bootstrap_skill_map(score: xr.DataArray, ref: xr.DataArray, n: int = 200, seed: int = 0, q=(5.0, 95.0)):
    """Percentiles over start-year resamples of the per-point skill score ``1 - mean score / mean ref``."""
    rng = np.random.default_rng(seed)
    s, r = score.transpose("Y", ...), ref.transpose("Y", ...)
    sv, rv = s.values.astype("f8"), r.values.astype("f8")
    ny = sv.shape[0]
    idx = rng.integers(0, ny, (n, ny))
    out = np.empty((n,) + sv.shape[1:])
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in range(n):
            out[b] = 1 - np.nanmean(sv[idx[b]], 0) / np.nanmean(rv[idx[b]], 0)
        pct = np.nanpercentile(out, q, axis=0)
    return xr.DataArray(pct, dims=("q",) + s.dims[1:], coords={"q": list(q), **{d: s[d] for d in s.dims[1:]}})


def common_years(*arrays):
    """The inputs restricted to the start years they all have, in the same order."""
    ys = sorted(set.intersection(*(set(a["Y"].values.tolist()) for a in arrays)))
    return [a.sel(Y=ys) for a in arrays]


def paired_bootstrap(stat_fn: Callable, A, B, n: int = 1000, block: int = 1, seed: int = 0,
                     q=(2.5, 50.0, 97.5)) -> np.ndarray:
    """Percentiles of ``stat_fn(A) - stat_fn(B)``, resampling the same start years for both.

    ``A`` and ``B`` are Y-indexed per-year scores, aligned on their common years.
    ``block > 1`` resamples runs of consecutive start years together.
    """
    A, B = common_years(A, B)
    rng = np.random.default_rng(seed)
    ny = A.sizes["Y"]
    nb = int(np.ceil(ny / block))
    diffs = []
    for _ in range(n):
        starts = rng.integers(0, ny - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:ny]
        diffs.append(np.asarray(stat_fn(A.isel(Y=idx)) - stat_fn(B.isel(Y=idx))))
    return np.percentile(np.array(diffs), q, axis=0)


# ---------------------------------------------------------------- area aggregation
AREA_SUM_TERMS = {
    "rpss": ("rps", "rps_clim"),
    "crpss": ("crps", "crps_clim"),
    "spread_ratio": ("total_var", "se"),
}


def yearly_area_sums(scores: xr.Dataset, weights: xr.DataArray) -> xr.Dataset:
    """Weighted area sums per (Y, L) of each score pair, over cells where both terms exist.

    Area skill scores are ratios of these sums (``area_skill``), so start-year
    bootstraps only resample a small (Y, L) table.
    """
    out = {}
    for score, (num, den) in AREA_SUM_TERMS.items():
        ok = scores[num].notnull() & scores[den].notnull()
        w = weights.where(ok, 0.0)
        out[f"{score}_num"] = (scores[num].fillna(0) * w).sum(("lat", "lon"))
        out[f"{score}_den"] = (scores[den].fillna(0) * w).sum(("lat", "lon"))
    out = xr.Dataset(out)
    return out.mean(SUBSET_DIM) if SUBSET_DIM in out.dims else out


def area_skill(sums: xr.Dataset, score: str, dim: str = "Y") -> xr.DataArray:
    """Area value of ``score`` from :func:`yearly_area_sums` (RPSS/CRPSS: 1 - num/den; spread ratio: sqrt)."""
    num, den = sums[f"{score}_num"].sum(dim), sums[f"{score}_den"].sum(dim)
    with np.errstate(invalid="ignore", divide="ignore"):
        if score == "spread_ratio":
            return np.sqrt(num / den)
        return 1 - num / den


# ---------------------------------------------------------------- everything per year
def compute_probabilistic_scores(
    Fa: xr.DataArray, Oa: xr.DataArray, *, min_years: int = 10, rank_seed: int = 0,
) -> xr.Dataset:
    """All per-year scores of one source and start month (drift/trend already removed).

    Cells with fewer than ``min_years`` paired start years, or fewer than three
    distinct observed values (terciles undefined), are NaN. ``acc`` (ensemble-mean
    correlation over Y) and ``obs_std`` are included for checks and masks.
    """
    Fa = Fa.transpose(*FORECAST_DIMS)
    Oa = Oa.transpose(*OBSERVATION_DIMS)
    fbar = Fa.mean("M", skipna=True)
    paired = fbar.notnull() & Oa.notnull()
    n_years = paired.sum("Y")
    usable = (n_years >= int(min_years)) & (distinct_count(Oa.where(paired)) >= 3)
    Fa, Oa = Fa.where(paired & usable), Oa.where(paired & usable)

    terms = spread_error_terms(Fa, Oa)
    terc = tercile_scores(Fa, Oa)
    ds = xr.merge([terms, terc])
    ds["crps"] = fair_crps(Fa, Oa)
    ds["crps_clim"] = crps_clim(Oa)
    ds["obs_rank"] = verification_rank(Fa, Oa, seed=rank_seed)
    fm = Fa.mean("M", skipna=True)
    fa_, oa_ = fm - fm.mean("Y"), Oa - Oa.mean("Y")
    ds["acc"] = (fa_ * oa_).sum("Y") / np.sqrt((fa_**2).sum("Y") * (oa_**2).sum("Y"))
    ds["obs_std"] = Oa.std("Y", ddof=1)
    ds["n_years"] = n_years.where(usable, 0).astype("int16")
    return ds.transpose("Y", "L", "lat", "lon", missing_dims="ignore")


def pooled_scores(
    scores: xr.Dataset, weights: xr.DataArray, *, dims=("Y", "lat", "lon"),
) -> xr.Dataset:
    """Area-pooled RPSS, CRPSS, ROCSS (upper/lower tercile) and spread/RMSE ratio per lead.

    With member subsets, RPSS/CRPSS/spread pool the cases of every subset and
    ROCSS is the mean of the per-subset ROC areas.
    """
    pooled = _pool_dims(scores, dims)
    out = {
        "rpss": skill_score(scores["rps"], scores["rps_clim"], dims=pooled, weights=weights),
        "crpss": skill_score(scores["crps"], scores["crps_clim"], dims=pooled, weights=weights),
        "spread_ratio": spread_rmse_ratio(scores, dims=pooled, weights=weights)["ratio"],
    }
    for event in TERCILE_EVENTS:
        area = roc_area_pooled(scores[f"p_{event}"], scores[f"o_{event}"], dims=dims, weights=weights)
        if SUBSET_DIM in area.dims:
            area = area.mean(SUBSET_DIM)
        out[f"rocss_{event}"] = 2 * area - 1
    return xr.Dataset(out)


def score_maps(scores: xr.Dataset) -> xr.Dataset:
    """Per-point maps over start years: RPSS, CRPSS, ROCSS (and p-values) and spread/RMSE ratio.

    With member subsets the ROC area is averaged and its p-value is the median over subsets.
    """
    pooled = _pool_dims(scores, ("Y",))
    out = {
        "rpss": skill_score(scores["rps"], scores["rps_clim"], dims=pooled),
        "crpss": skill_score(scores["crps"], scores["crps_clim"], dims=pooled),
        "spread_ratio": spread_rmse_ratio(scores, dims=pooled)["ratio"],
    }
    for event in TERCILE_EVENTS:
        roc = roc_area_map(scores[f"p_{event}"], scores[f"o_{event}"])
        if SUBSET_DIM in roc.dims:
            roc = xr.Dataset({"roc_area": roc["roc_area"].mean(SUBSET_DIM),
                              "pval": roc["pval"].median(SUBSET_DIM)})
        out[f"rocss_{event}"] = 2 * roc["roc_area"] - 1
        out[f"rocss_{event}_pval"] = roc["pval"]
    return xr.Dataset(out).transpose("L", "lat", "lon")


def mask_by(scores: xr.Dataset, keep: xr.DataArray | Mapping | None) -> xr.Dataset:
    """Blank every (lat, lon) score where ``keep`` is False."""
    if keep is None:
        return scores
    out = scores.copy()
    for name, var in scores.data_vars.items():
        if {"lat", "lon"} <= set(var.dims):
            out[name] = var.where(keep)
    return out


__all__ = [
    "AREA_SUM_TERMS", "FORECAST_DIMS", "OBSERVATION_DIMS", "SUBSET_DIM", "TERCILE_EVENTS",
    "align_observations_to_hindcast", "area_skill", "bootstrap_skill_map", "common_years",
    "compute_probabilistic_scores", "crps_clim", "detrend_ensemble", "distinct_count", "fair_crps",
    "init_years", "linear_detrend", "mask_by", "member_subsets", "paired_bootstrap", "pooled_scores", "rank_histogram",
    "reliability_counts", "roc_area_map", "roc_area_pooled", "score_maps", "skill_score",
    "spread_error_terms", "spread_rmse_ratio", "tercile_scores", "verification_rank",
    "yearly_area_sums",
]
