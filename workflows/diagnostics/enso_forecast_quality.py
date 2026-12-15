"""Niño-3.4 forecast quality beyond ACC: FOSIR vs Reanalysis on the approved folds.

Used by ``jupyter/sample_drift/01_enso_forecast_quality.ipynb``. The question is
whether, where the two initialization strategies have comparable anomaly
correlation, they give equally accurate and trustworthy ENSO forecasts.

Inputs (the ENSO-study archive, only read):

* ``raw/nino34_raw.nc``: raw Niño-3.4 SST, (strategy, init_month, init_year, member, lead),
  lead 0 = start month;
* ``raw/obs_reference.nc``: observed (HadISST1.1) monthly Niño-3.4;
* ``cv/cv_primary_membership.csv``: the approved fold table (role train / verify /
  excluded of every start in every held-out fold);
* ``cv_skill/cv_nino34_primary.nc``: the study's held-out anomalies, used only to
  check that the anomalies rebuilt here are the same;
* ``cv_skill/cv_benchmarks_primary.nc``: observed initial-state predictors S0
  (Niño-3.4) and H0 (equatorial Pacific heat content), month before the start.

Inside each held-out fold, and with the same training starts for both strategies:

* **climatology-corrected** forecasts: member anomalies from the training-start
  mean at each lead (the lead-dependent drift correction of the study);
* **calibrated** forecasts: the same anomalies after a two-parameter correction
  fitted on the training starts only, identical for both strategies: the
  ensemble mean is regressed onto the observations (slope ``a``) and member
  deviations from the mean are scaled by ``b`` so that the training spread
  matches the training error of the regressed mean;
* tercile thresholds: observed from the training observations, forecast from the
  training members of the same forecast version.

Scores per target (season mean of leads, e.g. leads 1-3 of a May start = JJA):
ensemble-mean ACC, RMSE and standard-deviation ratio; fair CRPS and CRPSS
against the training-observation climatology; spread, spread/error ratio
(``sqrt((1 + 1/M) mean s^2 / mean e^2)``, 1 for a reliable ensemble);
coverage of the member range (expected ``(M - 1)/(M + 1)`` = 0.82 for M = 10);
verification ranks, with the frequencies below the lowest and above the highest
member (``1/(M + 1)`` each when reliable); fair RPS and RPSS for cold/neutral/warm
Niño-3.4 tercile categories, fair Brier scores and skill scores per category,
sharpness (distance of the tercile probabilities from 1/3 each) and reliability in
a few fixed probability bins; and the MSE decomposition
``MSE / sd_o^2 = bias^2 / sd_o^2 + (q - r)^2 + (1 - r^2)``, ``q = sd_f / sd_o``.

Strategy differences are paired: every bootstrap draw resamples the same start
years for both strategies, in blocks of consecutive years.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from esp_lab import probabilistic_skill as ps

STRATEGIES = ("FOSIR", "Reanalysis")
VERSIONS = ("clim", "cal")
VERSION_LABELS = {"clim": "climatology-corrected", "cal": "calibrated"}

# Start -> target, lead 0 = start month.
TARGETS = {
    "May→JJA": dict(init_month=5, leads=(1, 2, 3), tests="short-lead evolution"),
    "May→DJF": dict(init_month=5, leads=(7, 8, 9), tests="development toward winter ENSO"),
    "Nov→DJF": dict(init_month=11, leads=(1, 2, 3), tests="short-lead mature-season prediction"),
    "Nov→JJA": dict(init_month=11, leads=(7, 8, 9), tests="decay, persistence or transition across spring"),
}

# Archive files and the fold table they were approved with (sha256 of the CSV bytes).
ARCHIVE_FILES = {
    "raw": "raw/nino34_raw.nc",
    "obs": "raw/obs_reference.nc",
    "membership": "cv/cv_primary_membership.csv",
    "cv_reference": "cv_skill/cv_nino34_primary.nc",
    "benchmarks": "cv_skill/cv_benchmarks_primary.nc",
}
APPROVED_MEMBERSHIP_SHA256 = "8f1add43d2148a6d1473728e764fddc117320ffa7d1210ff556666ab794ddef1"
APPROVED_SCHEME_HASH = "866cc1958449a3dbee4016ec13cb7bfe5a94ab9928decde898629f23bd1f5bb3"

# Scores returned by :func:`aggregate_scores`; for those in LOWER_IS_BETTER a negative
# FOSIR - Reanalysis difference favours FOSIR.
CATEGORIES = ("cold", "neutral", "warm")   # Niño-3.4 tercile categories (fold-specific terciles)
SCORES = ("acc", "rmse", "sd_ratio", "slope", "nmse", "nmse_bias", "nmse_amp", "nmse_corr",
          "crps", "crpss", "spread", "spread_error", "coverage", "below_min", "above_max",
          "rps", "rpss", "sharpness", "bs_cold", "bs_neutral", "bs_warm", "bss_cold", "bss_neutral",
          "bss_warm")
LOWER_IS_BETTER = ("rmse", "nmse", "crps", "rps", "bs_cold", "bs_neutral", "bs_warm")


# ---------------------------------------------------------------- inputs
def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_archive(data_dir, check_membership: bool = True) -> dict:
    """Read the archive and check that its fold table is the approved one.

    Returns ``raw`` (strategy, init_month, init_year, member, lead), ``obs``
    (init_month, init_year, lead: observed Niño-3.4 at each case's valid month),
    ``membership`` (DataFrame), ``predictors`` (init_month, init_year, predictor)
    and ``paths``.
    """
    data_dir = Path(data_dir)
    paths = {k: data_dir / v for k, v in ARCHIVE_FILES.items()}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"ENSO-study archive incomplete, missing: {missing}")
    if check_membership:
        sha = _sha256(paths["membership"])
        if sha != APPROVED_MEMBERSHIP_SHA256:
            raise ValueError(f"{paths['membership']} is not the approved fold table (sha256 {sha})")
        ref_hash = xr.open_dataset(paths["cv_reference"]).attrs.get("membership_sha256")
        if ref_hash != APPROVED_SCHEME_HASH:
            raise ValueError(f"{paths['cv_reference']} was built with folds {ref_hash}, not the approved scheme")

    with xr.open_dataset(paths["raw"]) as ds:
        raw = ds["nino34"].load()
    with xr.open_dataset(paths["obs"]) as ds:
        series = pd.Series(ds["nino34_obs"].values,
                           index=pd.MultiIndex.from_arrays([ds["obs_year"].values, ds["obs_month"].values]))
    vy, vm = raw["valid_year"], raw["valid_month"]
    keys = pd.MultiIndex.from_arrays([vy.values.ravel(), vm.values.ravel()])
    obs = xr.DataArray(series.reindex(keys).values.reshape(vy.shape), dims=vy.dims,
                       coords={d: raw[d] for d in vy.dims}, name="nino34_obs")
    with xr.open_dataset(paths["benchmarks"]) as ds:
        predictors = ds["predictors"].load()
    membership = pd.read_csv(paths["membership"])
    return dict(raw=raw, obs=obs, membership=membership, predictors=predictors, paths=paths)


def fold_roles(membership: pd.DataFrame, strategy: str, init_month: int) -> dict:
    """``{held-out year: training init years}`` of one strategy and start month."""
    sub = membership[(membership.strategy == strategy) & (membership.init_month == init_month)]
    out = {}
    for fold, g in sub.groupby("fold_year"):
        verify = g.loc[g.role == "verify", "init_year"].tolist()
        if verify != [fold]:
            raise ValueError(f"fold {fold} ({strategy}, month {init_month}) verifies {verify}, expected [{fold}]")
        out[int(fold)] = np.sort(g.loc[g.role == "train", "init_year"].to_numpy())
    return out


def check_against_reference(archive: Mapping, atol: float = 1e-10) -> pd.DataFrame:
    """Largest difference between the anomalies rebuilt here and the study's held-out anomalies."""
    with xr.open_dataset(archive["paths"]["cv_reference"]) as ref:
        ref = ref.load()
    rows = []
    for s in STRATEGIES:
        for m in (5, 11):
            raw = archive["raw"].sel(strategy=s, init_month=m)
            obs = archive["obs"].sel(init_month=m)
            dm = do = 0.0
            for y, train in fold_roles(archive["membership"], s, m).items():
                a = raw.sel(init_year=y) - raw.sel(init_year=train).mean(("init_year", "member"))
                o = obs.sel(init_year=y) - obs.sel(init_year=train).mean("init_year")
                dm = max(dm, float(abs(a - ref["nino34_anom"].sel(strategy=s, init_month=m, init_year=y)).max()))
                do = max(do, float(abs(o - ref["nino34_obs_anom"].sel(strategy=s, init_month=m, init_year=y)).max()))
            rows.append(dict(strategy=s, init_month=m, max_diff_model=dm, max_diff_obs=do))
    table = pd.DataFrame(rows)
    bad = table[(table.max_diff_model > atol) | (table.max_diff_obs > atol)]
    if len(bad):
        raise ValueError(f"rebuilt anomalies differ from the approved CV anomalies:\n{bad}")
    return table


# ---------------------------------------------------------------- calibration
def calibration_coefficients(train_members: np.ndarray, train_obs: np.ndarray) -> tuple[float, float]:
    """Mean slope ``a`` and member-deviation scale ``b`` from training anomalies.

    ``train_members`` is (year, member) and ``train_obs`` (year,), both anomalies
    from the training mean. ``a`` is the least-squares slope of the observations on
    the ensemble mean (no intercept: both have zero training mean). ``b`` makes the
    calibrated ensemble's error-consistent spread ``(1 + 1/M) b^2 s^2`` equal the
    residual variance of ``a * mean``.
    """
    m = train_members.mean(1)
    M = train_members.shape[1]
    a = float(np.sum(m * train_obs) / np.sum(m * m))
    resid_var = float(np.sum((train_obs - a * m) ** 2) / (len(m) - 1))
    s2 = float(np.mean(train_members.var(1, ddof=1)))
    b = float(np.sqrt(resid_var / ((1 + 1 / M) * s2)))
    return a, b


def apply_calibration(members: np.ndarray, a: float, b: float) -> np.ndarray:
    """``a * mean + b * (member - mean)`` along the last axis."""
    m = members.mean(-1, keepdims=True)
    return a * m + b * (members - m)


# ---------------------------------------------------------------- held-out forecasts
def heldout_forecasts(archive: Mapping, target: str, quantiles=(1 / 3, 2 / 3)) -> xr.Dataset:
    """Held-out season-mean forecasts of one target for both strategies and both versions.

    Variables, dims (version, strategy, year[, member]): ``fc`` member anomalies,
    ``obs`` observed anomaly, ``fc_lo``/``fc_hi`` and ``obs_lo``/``obs_hi`` fold
    tercile thresholds, ``crps_clim`` fair CRPS of the training-observation
    climatology, ``a``/``b`` calibration coefficients (1 for ``clim``), ``n_train``.
    """
    spec = TARGETS[target]
    m, leads = spec["init_month"], list(spec["leads"])
    raw_all = archive["raw"].sel(init_month=m)
    obs_all = archive["obs"].sel(init_month=m)
    out = {}
    for s in STRATEGIES:
        raw = raw_all.sel(strategy=s)
        folds = fold_roles(archive["membership"], s, m)
        for y, train in folds.items():
            clim = raw.sel(init_year=train).mean(("init_year", "member"))
            oclim = obs_all.sel(init_year=train).mean("init_year")
            seas = lambda da: da.sel(lead=leads).mean("lead")
            tr_f = seas(raw.sel(init_year=train) - clim).transpose("init_year", "member").values
            tr_o = seas(obs_all.sel(init_year=train) - oclim).values
            f = seas(raw.sel(init_year=y) - clim).transpose("member").values
            o = float(seas(obs_all.sel(init_year=y) - oclim))
            crps_c = float(ps._fair_crps_np(tr_o[:, None], np.array([o]))[0])
            olo, ohi = np.quantile(tr_o, quantiles)
            for v in VERSIONS:
                a, b = calibration_coefficients(tr_f, tr_o) if v == "cal" else (1.0, 1.0)
                ftr = apply_calibration(tr_f, a, b)
                flo, fhi = np.quantile(ftr.ravel(), quantiles)
                out[(v, s, y)] = dict(fc=apply_calibration(f, a, b), obs=o, fc_lo=flo, fc_hi=fhi,
                                      obs_lo=olo, obs_hi=ohi, crps_clim=crps_c, a=a, b=b,
                                      n_train=len(train))
    years = sorted({k[2] for k in out})
    members = archive["raw"]["member"].values
    shape = (len(VERSIONS), len(STRATEGIES), len(years))
    data = {}
    for name in ("obs", "fc_lo", "fc_hi", "obs_lo", "obs_hi", "crps_clim", "a", "b", "n_train"):
        arr = np.full(shape, np.nan)
        for (v, s, y), d in out.items():
            arr[VERSIONS.index(v), STRATEGIES.index(s), years.index(y)] = d[name]
        data[name] = (("version", "strategy", "year"), arr)
    fc = np.full(shape + (len(members),), np.nan)
    for (v, s, y), d in out.items():
        fc[VERSIONS.index(v), STRATEGIES.index(s), years.index(y)] = d["fc"]
    data["fc"] = (("version", "strategy", "year", "member"), fc)
    ds = xr.Dataset(data, coords=dict(version=list(VERSIONS), strategy=list(STRATEGIES), year=years,
                                      member=members))
    ds.attrs.update(target=target, init_month=m, leads=str(leads))
    return ds


# ---------------------------------------------------------------- per-year terms
def yearly_terms(ds: xr.Dataset) -> xr.Dataset:
    """Per-year verification terms: ensemble mean, error, fair CRPS, rank, coverage, tercile RPS."""
    fc, obs = ds["fc"], ds["obs"]
    M = fc.sizes["member"]
    em = fc.mean("member")
    s2 = fc.var("member", ddof=1)
    fcv = fc.transpose("member", ...).values
    crps = xr.DataArray(ps._fair_crps_np(fcv, obs.values), dims=obs.dims, coords=obs.coords)
    below = (fc < obs).sum("member")
    inside = (obs >= fc.min("member")) & (obs <= fc.max("member"))
    # Tercile probabilities from the fold's forecast thresholds, outcomes from its observed ones.
    p_cold = (fc < ds["fc_lo"]).sum("member") / M
    p_warm = (fc > ds["fc_hi"]).sum("member") / M
    o_cold = (obs < ds["obs_lo"]).astype(float)
    o_warm = (obs > ds["obs_hi"]).astype(float)
    c1, c2 = p_cold, 1 - p_warm
    k1, k2 = o_cold, 1 - o_warm
    rps = ((c1 - k1) ** 2 - c1 * (1 - c1) / (M - 1)) + ((c2 - k2) ** 2 - c2 * (1 - c2) / (M - 1))
    rps_clim = (1 / 3 - k1) ** 2 + (2 / 3 - k2) ** 2
    p_neutral, o_neutral = 1 - p_cold - p_warm, 1 - o_cold - o_warm
    fair_bs = lambda p, o: (p - o) ** 2 - p * (1 - p) / (M - 1)
    probs = dict(cold=(p_cold, o_cold), neutral=(p_neutral, o_neutral), warm=(p_warm, o_warm))
    brier = {f"bs_{k}": fair_bs(p, o) for k, (p, o) in probs.items()}
    brier.update({f"bs_clim_{k}": (1 / 3 - o) ** 2 for k, (p, o) in probs.items()})
    # Sharpness: total-variation distance of the tercile probabilities from climatology (0 .. 2/3).
    sharp = 0.5 * sum(abs(p - 1 / 3) for p, _ in probs.values())
    return xr.Dataset(dict(em=em, obs=obs, err=em - obs, se=(em - obs) ** 2, s2=s2, crps=crps,
                           crps_clim=ds["crps_clim"], rank=below, inside=inside.astype(float),
                           below_min=(obs < fc.min("member")).astype(float),
                           above_max=(obs > fc.max("member")).astype(float),
                           p_cold=p_cold, p_neutral=p_neutral, p_warm=p_warm,
                           o_cold=o_cold, o_neutral=o_neutral, o_warm=o_warm,
                           rps=rps, rps_clim=rps_clim, sharpness=sharp, **brier),
                      attrs=dict(n_members=M, **ds.attrs))


def aggregate_scores(t: xr.Dataset, idx: np.ndarray | None = None) -> xr.Dataset:
    """Scores over the (optionally resampled) years ``idx``; keeps every other dimension.

    ``idx`` may be 1-D (one resample) or 2-D (draw, year): all draws at once.
    """
    if idx is not None:
        idx = np.asarray(idx)
        dims = ("draw", "year") if idx.ndim == 2 else ("year",)
        t = t.drop_vars("year").isel(year=xr.DataArray(idx, dims=dims))
    M = t.attrs["n_members"]
    em, ob = t["em"], t["obs"]
    ema, oba = em - em.mean("year"), ob - ob.mean("year")
    cov = (ema * oba).mean("year")
    sd_f, sd_o = np.sqrt((ema ** 2).mean("year")), np.sqrt((oba ** 2).mean("year"))
    mse, ms2 = t["se"].mean("year"), t["s2"].mean("year")
    crps, crps_c = t["crps"].mean("year"), t["crps_clim"].mean("year")
    rps, rps_c = t["rps"].mean("year"), t["rps_clim"].mean("year")
    r, q = cov / (sd_f * sd_o), sd_f / sd_o
    out = dict(
        acc=r, rmse=np.sqrt(mse), sd_ratio=q, slope=cov / sd_f ** 2,
        # MSE / sd_o^2 = bias^2 / sd_o^2 + (q - r)^2 + (1 - r^2), population moments over the years.
        nmse=mse / sd_o ** 2, nmse_bias=(em.mean("year") - ob.mean("year")) ** 2 / sd_o ** 2,
        nmse_amp=(q - r) ** 2, nmse_corr=1 - r ** 2,
        crps=crps, crpss=1 - crps / crps_c, spread=np.sqrt(ms2),
        spread_error=np.sqrt((1 + 1 / M) * ms2 / mse), coverage=t["inside"].mean("year"),
        below_min=t["below_min"].mean("year"), above_max=t["above_max"].mean("year"),
        rps=rps, rpss=1 - rps / rps_c, sharpness=t["sharpness"].mean("year"))
    for k in CATEGORIES:
        out[f"bs_{k}"] = t[f"bs_{k}"].mean("year")
        out[f"bss_{k}"] = 1 - out[f"bs_{k}"] / t[f"bs_clim_{k}"].mean("year")
    return xr.Dataset(out)


# ---------------------------------------------------------------- paired, dependence-aware uncertainty
def block_indices(n_years: int, n_draws: int, block: int, seed: int = 0) -> np.ndarray:
    """(n_draws, n_years) moving-block bootstrap indices; ``block = 1`` is the iid bootstrap."""
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n_years / block))
    starts = rng.integers(0, n_years - block + 1, size=(n_draws, nb))
    idx = (starts[..., None] + np.arange(block)).reshape(n_draws, -1)[:, :n_years]
    return idx


def score_table(terms: Mapping[str, xr.Dataset], n_draws: int = 2000, block: int = 3, seed: int = 0,
                q=(5.0, 95.0)) -> pd.DataFrame:
    """Long table of every score, target, version and strategy with paired difference intervals.

    The same draws of start years are used for both strategies, both versions and
    every score of a target, so the intervals of the differences are paired.
    Columns: value and interval per strategy, ``diff`` (FOSIR - Reanalysis), its
    interval and ``p_diff_gt0`` (fraction of draws with a positive difference).
    """
    rows = []
    for target, t in terms.items():
        full = aggregate_scores(t)
        idx = block_indices(t.sizes["year"], n_draws, block, seed)
        draws = aggregate_scores(t, idx)
        diff_draws = draws.sel(strategy="FOSIR") - draws.sel(strategy="Reanalysis")
        for score in SCORES:
            for v in t["version"].values:
                row = dict(target=target, version=str(v), score=score)
                for s in STRATEGIES:
                    d = draws[score].sel(version=v, strategy=s).values
                    row[s] = float(full[score].sel(version=v, strategy=s))
                    row[f"{s}_p{q[0]:g}"], row[f"{s}_p{q[1]:g}"] = np.nanpercentile(d, q)
                dd = diff_draws[score].sel(version=v).values
                row["diff"] = row["FOSIR"] - row["Reanalysis"]
                row[f"diff_p{q[0]:g}"], row[f"diff_p{q[1]:g}"] = np.nanpercentile(dd, q)
                row["p_diff_gt0"] = float(np.mean(dd > 0))
                rows.append(row)
    return pd.DataFrame(rows)


def classify_targets(table: pd.DataFrame, acc_margin: float = 0.1, version: str = "clim",
                     quality_scores: Sequence[str] = ("rmse", "crps", "rps", "spread_error", "sd_ratio"),
                     q=(5.0, 95.0)) -> pd.DataFrame:
    """Which targets have comparable ACC, and which quality differences have intervals excluding 0.

    ACC is called comparable when the whole difference interval lies inside
    ``±acc_margin`` (a pre-specified equivalence margin); ``inconclusive`` when the
    interval is wider than the margin but includes 0. Null results are kept.
    """
    lo, hi = f"diff_p{q[0]:g}", f"diff_p{q[1]:g}"
    rows = []
    for target, g in table[table.version == version].groupby("target", sort=False):
        acc = g[g.score == "acc"].iloc[0]
        if acc[lo] >= -acc_margin and acc[hi] <= acc_margin:
            acc_status = "comparable"
        elif acc[lo] > 0 or acc[hi] < 0:
            acc_status = "different"
        else:
            acc_status = "inconclusive"
        robust = [f"{r.score} {r['diff']:+.2f} [{r[lo]:+.2f}, {r[hi]:+.2f}]"
                  for _, r in g[g.score.isin(quality_scores)].iterrows() if r[lo] > 0 or r[hi] < 0]
        rows.append(dict(target=target, acc_FOSIR=acc.FOSIR, acc_Reanalysis=acc.Reanalysis,
                         acc_diff=acc["diff"], acc_interval=f"[{acc[lo]:+.2f}, {acc[hi]:+.2f}]",
                         acc_status=acc_status,
                         quality_differences_excluding_0="; ".join(robust) or "none"))
    return pd.DataFrame(rows)


def reliability_table(t: xr.Dataset, category: str = "warm", edges=(0.0, 0.25, 0.55, 1.0),
                      level: float = 0.90) -> pd.DataFrame:
    """Reliability of one tercile category in a few fixed probability bins, with counts.

    Per version, strategy and bin: number of forecasts, mean forecast probability,
    observed frequency and its Wilson ``level`` interval (years treated as
    independent, so approximate). The last bin includes its upper edge.
    """
    from scipy.stats import norm

    z = norm.ppf(0.5 + level / 2)
    rows = []
    for v in t["version"].values:
        for s in t["strategy"].values:
            p = t[f"p_{category}"].sel(version=v, strategy=s).values
            o = t[f"o_{category}"].sel(version=v, strategy=s).values
            b = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
            for i in range(len(edges) - 1):
                sel = b == i
                n = int(sel.sum())
                row = dict(version=str(v), strategy=str(s), bin=f"[{edges[i]:.2f}, {edges[i + 1]:.2f}"
                           + ("]" if i == len(edges) - 2 else ")"), n=n,
                           p_mean=float(p[sel].mean()) if n else np.nan,
                           obs_freq=float(o[sel].mean()) if n else np.nan, lo=np.nan, hi=np.nan)
                if n:
                    f = row["obs_freq"]
                    c = (f + z * z / (2 * n)) / (1 + z * z / n)
                    h = z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / (1 + z * z / n)
                    row["lo"], row["hi"] = c - h, c + h
                rows.append(row)
    return pd.DataFrame(rows)


def coverage_expected(n_members: int, n_years: int, q=(5.0, 95.0)) -> tuple[float, float, float]:
    """Expected member-range coverage of a reliable ensemble and its binomial range over ``n_years``.

    An exchangeable observation falls outside the member range with probability
    ``2/(M + 1)``. The range treats years as independent, so it is approximate.
    """
    from scipy.stats import binom

    p = (n_members - 1) / (n_members + 1)
    lo, hi = binom.ppf(np.asarray(q) / 100, n_years, p) / n_years
    return p, float(lo), float(hi)


def rank_histograms(t: xr.Dataset) -> xr.DataArray:
    """Counts of the observation's rank (0..M) per version and strategy."""
    M = t.attrs["n_members"]
    counts = xr.apply_ufunc(lambda r: np.bincount(r.astype(int), minlength=M + 1), t["rank"],
                            input_core_dims=[["year"]], output_core_dims=[["rank_bin"]], vectorize=True)
    return counts.assign_coords(rank_bin=np.arange(M + 1))


# ---------------------------------------------------------------- initial-state dependence (Example B)
def initial_state_regression(t: xr.Dataset, predictors: xr.DataArray, init_month: int,
                             idx_draws: np.ndarray | None = None) -> pd.DataFrame:
    """Regression of the ensemble-mean error on the standardized observed S0 and H0.

    ``err = c + beta_S * S0 + beta_H * H0 + e`` per version and strategy, plus the
    same regression for the paired error difference (FOSIR - Reanalysis). Intervals
    come from the paired bootstrap draws ``idx_draws``; ``max_jackknife_shift`` is
    the largest change of each coefficient when one start year is left out, and
    ``most_influential`` that year. Continuous predictors, no transition groups.
    """
    P = predictors.sel(init_month=init_month, init_year=t["year"].values)
    X = np.column_stack([np.ones(t.sizes["year"])] +
                        [((p := P.sel(predictor=k).values) - p.mean()) / p.std() for k in ("S0", "H0")])
    years = t["year"].values

    def fit(y, rows=slice(None)):
        return np.linalg.lstsq(X[rows], y[rows], rcond=None)[0][1:]

    rows = []
    for v in t["version"].values:
        errs = {s: t["err"].sel(version=v, strategy=s).values for s in STRATEGIES}
        errs["FOSIR - Reanalysis"] = errs["FOSIR"] - errs["Reanalysis"]
        for name, e in errs.items():
            beta = fit(e)
            jack = np.array([fit(e, np.delete(np.arange(len(e)), i)) for i in range(len(e))])
            shift = np.abs(jack - beta)
            boot = np.array([fit(e, i) for i in idx_draws]) if idx_draws is not None else None
            for j, k in enumerate(("S0", "H0")):
                row = dict(version=str(v), series=name, predictor=k, beta=beta[j],
                           max_jackknife_shift=shift[:, j].max(),
                           most_influential=int(years[shift[:, j].argmax()]))
                if boot is not None:
                    row["p5"], row["p95"] = np.percentile(boot[:, j], (5, 95))
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- outputs
def write_table(df: pd.DataFrame, path: Path, float_format: str = "%.4f") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format=float_format)
    return path
