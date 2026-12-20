# ESP-Lab

- [ESP-Lab](#esp-lab)
  - [Badges](#badges)
  - [Overview](#overview)
  - [E3SM S2D Extensions](#e3sm-s2d-extensions)
  - [Analysis & Diagnostic Suite (`jupyter/`)](#analysis--diagnostic-suite-jupyter)
  - [Interactive Web Viewer](#interactive-web-viewer)
  - [Data Organization & Output Conventions](#data-organization--output-conventions)
    - [Diagnostic Data Layout (`S2D_DIAG_ROOT`)](#diagnostic-data-layout-s2d_diag_root)
    - [NetCDF File Naming Conventions](#netcdf-file-naming-conventions)
    - [Figure Naming Conventions (`FIGURE_OUTDIR`)](#figure-naming-conventions-figure_outdir)
  - [Installation](#installation)
    - [Developer Installation (Conda Environment)](#developer-installation-conda-environment)
    - [Installation into Existing Conda Environment](#installation-into-existing-conda-environment)
    - [PyPI Package](#pypi-package)
  - [Documentation & Links](#documentation--links)
  - [Acknowledgments](#acknowledgments)
  - [Citation](#citation)
  - [License](#license)

## Badges
| CI          |                                                               [![Code Coverage Status][codecov-badge]][codecov-link] |
| :---------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| **Docs**    |                                                                     [![Documentation Status][rtd-badge]][rtd-link]                                                                     |
| **Package** |                                                                             [![PyPI][pypi-badge]][pypi-link]                                                                           |
| **License** |                                                                         [![License][license-badge]][repo-link]                                                                         |

## Overview
ESP-Lab is an Earth System Predictions Python package originally designed to enable users to effectively perform I/O operations and statistics on [SMYLE (The Seasonal-to-Multiyear Large Ensemble)](https://doi.org/10.5194/gmd-2022-60) data. It provides a foundational toolkit for analyzing subseasonal-to-multiyear predictions of climate variability and environmental change.

Key capabilities include:
- Efficient lead-time slicing and indexing across hindcast ensembles spanning 1 month to multiple years.
- Dask-distributed data processing and memory-optimized preprocessors.
- Statistical verification metrics (deterministic skill, ACC, RMSE, ensemble distributions, and detrending).

## E3SM S2D Extensions
This edition extends ESP-Lab to fully support analysis and verification of **E3SM (Energy Exascale Earth System Model)** subseasonal-to-decadal (S2D) hindcasts alongside CESM-SMYLE, NMME, and observational reference benchmarks:

- **E3SM Hindcast Workflows**: Native support for E3SM file naming, spatial grids, variable structures, and multi-start initialization cycles (production: May and November; February and August are an option for development).
- **Multi-Model Intercomparisons**: Standardized diagnostic pipelines evaluating E3SM against CESM-SMYLE, NMME models, and observational datasets (e.g., ERA5, GPCP, HadISST).
- **Streamlined Diagnostics Package**: Modular diagnostic workflows under `esp_lab.diagnostics` covering SST indices, ENSO teleconnections, modes of variability (PDO, AMO, NAO), native equatorial Pacific longitudinal index (ELI), and initialization shock.
- **Robust Dask Automation**: Resilient Dask distributed cluster lifecycle, file locking safeguards on network filesystems (GPFS/CFS), and worker memory management.

### NMME source-adapter and cross-source workflows

The modes-of-variability runner accepts NMME archives through `--nmme-root`, `--nmme-models`, and `--nmme-fixed-dir`. It resolves pressure modes to the archive `prmsl` field and temperature modes to `sst`, records that resolution in the cache signature, preserves only archive-populated native leads, and records versioned SST land-mask provenance. Each NMME model's drift is removed with its own climatology. NMME skill has one definition (`workflows/modes_of_variability/cross_source.py`): the line is the skill of the equal-weight multi-model forecast and the band is the min–max of the individual models' skill. The default cohort is May/November starts in 1982–2010 with every model that covers them (20 of 23); the years, the model list, or a single model are user options.

Notebooks `3a`, `4a`, and `5a` draw a second figure per index or mode (`..._nmme1982_2010`) with E3SM and CESM-SMYLE re-scored over the NMME start years; set `include_nmme = False` to skip it. They read per-model NMME products under `s2d_diag/NMME/` (`sst_index_by_model/` from `scripts/run_process_nmme_regional_sst.py`; `modes_variability/` from the modes runner with `--sources obs nmme`) and print the build command when one is missing.

[`scripts/slurm/nmme_cross_source_test.slurm`](scripts/slurm/nmme_cross_source_test.slurm) runs the NMME comparison end to end (per-model processing, then E3SM vs NMME figures); its options are documented in [`scripts/slurm/README.md`](scripts/slurm/README.md). Generated diagnostics are intentionally not versioned.

## Analysis & Diagnostic Suite (`jupyter/`)
The primary evaluation workflows are organized sequentially under the [`jupyter/`](jupyter/) directory:

The refactored `1a_*`, `1b_*`, and `1c_*` families separate ACC, anomaly-based RMSE maps, and direct raw-value RMSE comparisons, respectively, with `atm`, `lnd`, and `ocn` variants. Atmosphere and ocean workflows can compare against CESM-SMYLE; land workflows compare E3SM cases against a configured land reference. Land `1b` reuses or computes the same normalized-RMSE skill caches as land `1a`. Land `1c` requires an absolute-value reference: the C3S TWSA anomaly product used for `TWS` is suitable for `1a`/`1b`, so for `TWS` `1c` prepares its inputs but skips the direct-RMSE cells with a message.

Fields without a CESM-SMYLE benchmark (ocean `SSS` and `OHC700`, and all land fields) show the E3SM cases only. Every `1a` and `1b` notebook also draws a **case-difference** figure: each E3SM experiment minus a selected control case (`ACC_DIFFERENCE_CONTROL` / `RMSE_DIFFERENCE_CONTROL`, default `E3SM-Reanalysis`).

The `1d_*_map` notebooks score the ensemble *distribution* rather than its mean. They read the member-resolved anomalies and observations that `1a` already caches (run `1a` for a field first), keep the `1a` fixed drift and linear detrending (the ensemble-mean ACC matches `1a`), and use leave-one-year-out rank terciles and fair (ensemble-size corrected) scores so 10-member E3SM and 20-member CESM-SMYLE compare fairly. Run `2b` after `1d` to plot regional curves and paired source differences from the existing per-start-year score caches. Both `2a` and `2b` take the regions and figure settings from the notebook.

| Notebook | Focus Area | Description |
|---|---|---|
| [`0_run_cesm_smyle_benchmark.ipynb`](jupyter/0_run_cesm_smyle_benchmark.ipynb) | Benchmark Data | Dask-distributed preprocessing of CESM-SMYLE hindcasts |
| [`1a_atm_leadtime_acc_skill_map.ipynb`](jupyter/1a_atm_leadtime_acc_skill_map.ipynb) | Atmospheric Skill | Lead-time anomaly correlation coefficient (ACC) maps |
| [`1a_lnd_leadtime_acc_skill_map.ipynb`](jupyter/1a_lnd_leadtime_acc_skill_map.ipynb) | Land Skill | Land lead-time ACC maps (H2OSNO, H2OSOI, TWS) |
| [`1a_ocn_leadtime_acc_skill_map.ipynb`](jupyter/1a_ocn_leadtime_acc_skill_map.ipynb) | Ocean Skill | Ocean lead-time ACC maps (SST, SSS, OHC700) |
| [`1b_atm_leadtime_rmse_skill_map.ipynb`](jupyter/1b_atm_leadtime_rmse_skill_map.ipynb) | Error Maps | Anomaly RMSE skill maps (atmosphere: TREFHT, TS, PRECT, PSL) |
| [`1b_ocn_leadtime_rmse_skill_map.ipynb`](jupyter/1b_ocn_leadtime_rmse_skill_map.ipynb) | Error Maps | Anomaly RMSE skill maps (ocean: SST, SSS, OHC700) |
| [`1b_lnd_leadtime_rmse_skill_map.ipynb`](jupyter/1b_lnd_leadtime_rmse_skill_map.ipynb) | Error Maps | Normalized RMSE skill maps with a CONUS zoom (land: H2OSNO, H2OSOI, TWS) |
| [`1c_atm_leadtime_rmse_compare.ipynb`](jupyter/1c_atm_leadtime_rmse_compare.ipynb) | Model Comparison | Direct (bias-inclusive) RMSE and significance-tested model differences (atmosphere) |
| [`1c_ocn_leadtime_rmse_compare.ipynb`](jupyter/1c_ocn_leadtime_rmse_compare.ipynb) | Model Comparison | Direct (bias-inclusive) RMSE and significance-tested model differences (ocean: SST, SSS, OHC700) |
| [`1c_lnd_leadtime_rmse_compare.ipynb`](jupyter/1c_lnd_leadtime_rmse_compare.ipynb) | Model Comparison | Direct-RMSE comparison between E3SM land cases, global and CONUS (absolute-value reference required; skipped for TWS) |
| [`1d_atm_leadtime_prob_skill_map.ipynb`](jupyter/1d_atm_leadtime_prob_skill_map.ipynb) | Probabilistic Skill Maps | Per-year ensemble scores, maps (tercile RPSS, CRPSS, ROCSS, spread/RMSE), rank histograms and reliability diagrams (atmosphere; E3SM and CESM-SMYLE) |
| [`1d_ocn_leadtime_prob_skill_map.ipynb`](jupyter/1d_ocn_leadtime_prob_skill_map.ipynb) | Probabilistic Skill Maps | The same for SST, SSS and OHC700 (CESM-SMYLE for SST) |
| [`1d_lnd_leadtime_prob_skill_map.ipynb`](jupyter/1d_lnd_leadtime_prob_skill_map.ipynb) | Probabilistic Skill Maps | The same for H2OSNO, H2OSOI and TWS, with a CONUS RPSS zoom |
| [`1d_ice_leadtime_prob_skill_map.ipynb`](jupyter/1d_ice_leadtime_prob_skill_map.ipynb) | Probabilistic Skill Maps | The same for sea-ice concentration on Arctic and Antarctic polar caps |
| [`2a_atm_regional_leadtime_skill.ipynb`](jupyter/2a_atm_regional_leadtime_skill.ipynb) | Regional Skill | Regional ACC and nRMSE versus lead (seasonal rows from 1a_atm, monthly ALL-init row) for TREFHT, TS, PRECT and PSL; E3SM and CESM-SMYLE |
| [`2a_lnd_regional_leadtime_skill.ipynb`](jupyter/2a_lnd_regional_leadtime_skill.ipynb) | Regional Skill | Regional ACC and nRMSE versus lead for TWS, H2OSNO and H2OSOI (from 1a_lnd) |
| [`2a_ocn_regional_leadtime_skill.ipynb`](jupyter/2a_ocn_regional_leadtime_skill.ipynb) | Regional Skill | Regional ACC and nRMSE versus lead for SST, SSS and OHC700 (from 1a_ocn); CESM-SMYLE for SST |
| [`2a_ice_regional_leadtime_skill.ipynb`](jupyter/2a_ice_regional_leadtime_skill.ipynb) | Regional Skill | Arctic and Antarctic ACC and nRMSE versus lead for sea-ice concentration (from 1a_ice) |
| [`2b_atm_regional_probabilistic_skill.ipynb`](jupyter/2b_atm_regional_probabilistic_skill.ipynb) | Regional Probabilistic Skill | Regional curves and paired source differences for TREFHT, TS, PRECT and PSL (from 1d_atm) |
| [`2b_lnd_regional_probabilistic_skill.ipynb`](jupyter/2b_lnd_regional_probabilistic_skill.ipynb) | Regional Probabilistic Skill | The same for TWS, H2OSNO and H2OSOI (from 1d_lnd) |
| [`2b_ocn_regional_probabilistic_skill.ipynb`](jupyter/2b_ocn_regional_probabilistic_skill.ipynb) | Regional Probabilistic Skill | The same for SST, SSS and OHC700 (from 1d_ocn) |
| [`2b_ice_regional_probabilistic_skill.ipynb`](jupyter/2b_ice_regional_probabilistic_skill.ipynb) | Regional Probabilistic Skill | The same for Arctic or Antarctic sea-ice concentration (from 1d_ice) |
| [`3a_sst_skill_ts.ipynb`](jupyter/3a_sst_skill_ts.ipynb) | Ocean Skill | SST index skill time series (E3SM, CESM-SMYLE), plus an NMME comparison over 1982–2010 |
| [`3b_sst_telecon.ipynb`](jupyter/3b_sst_telecon.ipynb) | Teleconnections | Sea surface temperature teleconnection diagnostics |
| [`4a_eli_skill_ts.ipynb`](jupyter/4a_eli_skill_ts.ipynb) | Tropical Pacific | Equatorial Longitude Index (ELI) skill time series, plus an NMME comparison over 1982–2010 |
| [`4b_eli_diagnostics.ipynb`](jupyter/4b_eli_diagnostics.ipynb) | ELI Diagnostics | Native & regridded ELI diagnostics across starts |
| [`4c_eli_telecon.ipynb`](jupyter/4c_eli_telecon.ipynb) | Teleconnections | ELI precipitation and temperature teleconnections |
| [`5a_atm_mov_analysis.ipynb`](jupyter/5a_atm_mov_analysis.ipynb) | Modes of Variability | Extratropical atmospheric modes (NAM, NAO, SAM, PNA, NPO, EA, SCA, PSA1, PSA2; sea-level pressure): EOF projection, seasonal and monthly skill, PC time series, patterns, and an NMME comparison over 1982–2010 |
| [`5a_ocn_mov_analysis.ipynb`](jupyter/5a_ocn_mov_analysis.ipynb) | Modes of Variability | Ocean-coupled modes (PDO, NPGO, AMO; SST): the same diagnostics plus global SST teleconnection maps |
| [`5b_atm_mov_telecon.ipynb`](jupyter/5b_atm_mov_telecon.ipynb) | Teleconnections | Teleconnection patterns of the extratropical atmospheric modes |
| [`5b_ocn_mov_telecon.ipynb`](jupyter/5b_ocn_mov_telecon.ipynb) | Teleconnections | Teleconnection patterns of the ocean-coupled modes |
| [`6a_atm_shock_ts.ipynb`](jupyter/6a_atm_shock_ts.ipynb) | Initialization Shock | Atmosphere: lead-year drift and initialization shock of global-mean TS, TREFHT, PRECT, PSL (E3SM, CESM-SMYLE) |
| [`6a_ice_shock_ts.ipynb`](jupyter/6a_ice_shock_ts.ipynb) | Initialization Shock | Sea ice: lead-year drift and initialization shock of Arctic and Antarctic sea-ice area (E3SM) |
| [`6a_ocn_shock_ts.ipynb`](jupyter/6a_ocn_shock_ts.ipynb) | Initialization Shock | Ocean: lead-year drift and initialization shock of global-ocean SST, SSS and OHC700 (E3SM; CESM-SMYLE for SST) |
| [`6b_atm_shock_index.ipynb`](jupyter/6b_atm_shock_index.ipynb) | Shock Indices | Atmosphere: monthly standardized RMSE/MAE by lead month |
| [`6b_ice_shock_index.ipynb`](jupyter/6b_ice_shock_index.ipynb) | Shock Indices | Sea ice: monthly standardized RMSE/MAE of Arctic and Antarctic sea-ice area by lead month |
| [`6b_ocn_shock_index.ipynb`](jupyter/6b_ocn_shock_index.ipynb) | Shock Indices | Ocean: monthly standardized RMSE/MAE of global-ocean SST, SSS and OHC700 by lead month |
| [`7a_tc_method_analysis.ipynb`](jupyter/7a_tc_method_analysis.ipynb) | Tropical Cyclones | TempestExtremes tracking method and parameter comparison |
| [`7b_tc_leadtime_analysis.ipynb`](jupyter/7b_tc_leadtime_analysis.ipynb) | Tropical Cyclones | TC lead-time density, IBTrACS comparison, and ENSO regression |
| [`8_run_viewer_webpage.ipynb`](jupyter/8_run_viewer_webpage.ipynb) | Gallery Webpage | Interactive HTML diagnostics viewer generator |

### Run controls
Each workflow notebook starts with the same run-control block, so a rerun never needs edits deeper in the notebook:

```python
derivation_mode = "auto"   # "auto": reuse valid caches, rebuild stale ones; "rebuild": recompute; "require": fail if a cache is missing
recompute_skill = False    # force the notebook's own skill/comparison caches (names vary: recompute_compare, recompute_telecon, ...)
```

Caches are reused only when their stored provenance attributes match the current settings; otherwise they are rebuilt in place under the same fixed name.

## Interactive Web Viewer
ESP-Lab includes a responsive HTML web generator (`esp_lab.diagnostics.web`) that compiles all evaluation figures into a standalone, browsable diagnostics gallery.

- **Live Web Gallery**: [NERSC CFS E3SM-S2D Diagnostics Portal](https://portal.nersc.gov/cfs/e3sm/zhan391/e3sm-s2d_diag/) — 951 figures across lead-time ACC and RMSE, regional skill, SST indices, modes of variability, ELI, initial shock, teleconnections, and tropical cyclones. See the [gallery overview](docs/source/gallery.md) for its sections and example figures.
- **Features**:
  - **Quick Buttons View**: One-page matrix with one row per field (or index/mode) and one button per figure type; greyed buttons mark figures that do not exist for that row (e.g. no CESM-SMYLE comparison for SSS).
  - **Lead-time RMSE labels** say what each figure shows: `RMSE Skill Map` (1b anomaly RMSE), `nRMSE Difference` (E3SM minus CESM-SMYLE), `Case Difference` (E3SM minus control), `Total RMSE` and `RMSE Difference` (1c, bias included).
  - **Driver Mode Filter**: In the Teleconnections section, filter by driving index or mode (Niño3.4, PDO, NAO, ...).
  - **Lightbox Modal**: Click any diagnostic button to pop out the full-resolution graphic with caption and download link.

## Data Organization & Output Conventions
Diagnostic outputs are structured in two complementary layers: analysis NetCDF datasets (`S2D_DIAG_ROOT`) and public web figures (`FIGURE_OUTDIR`).

All notebooks resolve their machine-specific roots (`S2D_DIAG_ROOT`, `FIGURE_OUTDIR`, the raw model archive, the obs archive, and the supplemental reference-data directory) through `esp_lab.env_paths`, which defaults to the paths documented below but can be overridden per account with `ESP_LAB_S2D_DIAG_ROOT`, `ESP_LAB_FIGURE_ROOT`, `ESP_LAB_RAW_MODEL_ROOT`, `ESP_LAB_OBS_ROOT`, and `ESP_LAB_DATA_ROOT` environment variables, so a different NERSC account can run the workflow without editing notebook source.

### Diagnostic Data Layout (`S2D_DIAG_ROOT`)
The analysis archive follows an **experiment-first** and **observation-first** canonical structure:

```
<S2D_DIAG_ROOT>/
├── 4DEnVarOcn/          # E3SM S2D with 4DEnVar ocean initial conditions
├── JRA55_FOSIRL/        # E3SM S2D with JRA55/FOSIRL ocean/sea-ice ICs
├── Reanalysis/          # E3SM S2D reanalysis-initialized hindcasts (formerly BruteForce)
├── CESM-SMYLE/          # CESM-SMYLE benchmark hindcasts
├── NMME/                # Multi-model NMME SST benchmark runs
├── observations/        # Observational reference products (ERA5, HadISST, C3S, GPCP)
├── multimodel/          # Cross-experiment combined metrics and teleconnections
└── tmp/                 # File inventories, manifests, and workflow logs
```

### NetCDF File Naming Conventions
Within each experiment or multi-model directory, subdirectories partition datasets by diagnostic type using deterministic naming patterns:

| Diagnostic Area | Directory Path | File Naming Pattern & Example |
|:---|:---|:---|
| **Lead-Time Skill (seasonal)** | `<source>/leadtime_acc/skill/{atm,ocn,lnd}/{FIELD}/` | `{source}_init{MM}_{FIELD}_skill_y{start}-{end}_ny{N}_clim_{c0}_{c1}_l1-8[_detrend].nc`<br>*(e.g., `JRA55_FOSIRL_init05_PRECT_skill_y1980-2011_ny32_clim_1981_2010_l1-8_detrend.nc`)* |
| **Lead-Time Skill (monthly, 2a)** | `<source>/leadtime_acc/skill_monthly/{realm}/{FIELD}/` | `{source}_init{MM}_{FIELD}_monthly_skill_y{start}-{end}_clim{c0}-{c1}_l1-24.nc` |
| **Prepared inputs** | `<source>/leadtime_acc/prepared_skill/{realm}/{FIELD}/` | `{source}_init{MM}_{FIELD}_seasonal_anomaly_y{start}-{end}_ny{N}_clim_{c0}_{c1}_m{members}_l{leads}_{grid}_{units}.nc` |
| **Direct RMSE (1c)** | `<source>/leadtime_acc/comparison/{realm}/direct_rmse/{FIELD}/`<br>`<source>/leadtime_rmse/inputs/{atm,ocn}/{FIELD}/` | `{source}_{FIELD}_direct_rmse_init{MM}_years_{start}-{end}_ny{N}.nc`<br>`{source}_minus_{reference}_{FIELD}_direct_rmse_diff_init{MM}_years_{start}-{end}_ny{N}.nc` |
| **Probabilistic skill (1d)** | `<source>/leadtime_prob/skill/{atm,ocn,lnd,ice}/{FIELD}/` | `{source}_init{MM}_{FIELD}_probskill_y{start}-{end}_ny{N}_clim_{c0}_{c1}_l1-8_{grid}[_detrend].nc` (per-year RPS, CRPS, tercile probabilities, spread/error terms, observed rank) |
| **Teleconnections** | `<source>/leadtime_telec/` | `{source}_teleconnection_{index}_{VAR}_verify{start}_{end}_{grid}.nc`, one per forecast system with its observed maps included; reused only when its stored fingerprint matches<br>*(e.g., `JRA55_FOSIRL_teleconnection_AMO_PSL_verify1981_2011_5x5deg.nc`)* |
| **Modes of Var** | `<source>/modes_variability/{fields,modes,regression_patterns,skill}/` | Skill: `{source}_init{MM}_{MODE}_eof_skill_eofref{y0}_{y1}_init{y0}_{y1}_clim{c0}_{c1}_..._detrend.nc` |
| **SST & ELI indices** | `<source>/sst_index/timeseries/`<br>`multimodel/eli/` | `{source}_init{MM}_TS_y{start}-{end}_N{members}_M{leads}_{INDEX}SST_{mon,seas}.nc`<br>`{source}_init{MM}_ELI[_native]_y{start}-{end}_N{members}_M{leads}[_seas].nc`, `eli_multimodel_skill_{start}_{end}.nc` |
| **Initial Shock** | `<source>/initial_shock/metrics/{realm}/{FIELD}/`<br>`multimodel/initial_shock/tables/` | `{source}_init{MM}_{start}_{end}.nc` *(e.g., `JRA55_FOSIRL_init05_1980_2011.nc`)* |
| **Tropical Cyclones** | `<source>/tc_track/` | `{source}_tc_lead_track_density[_enso_regression]_{case_prefix}_set3_{start}_{end}[_hadisst1.1].nc` |

Every file name starts with its folder's source name (`JRA55_FOSIRL`, `Reanalysis`, `4DEnVarOcn`, `CESM-SMYLE`, `NMME`, or an observation product such as `ERA5`), the initialization month is its own `_init{MM}_` token, and names carry no provenance hashes: provenance lives in NetCDF attributes and a stale cache is rebuilt in place.

### Figure Naming Conventions (`FIGURE_OUTDIR`)
All diagnostic plots are published into a unified web-accessible root (e.g., `/global/cfs/cdirs/e3sm/www/zhan391/e3sm-s2d_diag/`) with semantic, self-describing scientific naming:

| Diagnostic Group | Notebook | Figure Filename Pattern | Example Figures |
|:---|:---:|:---|:---|
| **Atmospheric / Ocean ACC** | `1a_atm`, `1a_ocn` | `fig_{atm,ocn}_acc_{field}_acc[_{type}].png`, type ∈ `compare`, `difference`, `distribution`, `case_difference` | `fig_atm_acc_prect_acc.png`, `fig_ocn_acc_sss_acc_case_difference.png` |
| **Land ACC** | `1a_lnd` | `fig_lnd_acc_{field}_acc[_case_difference].png` | `fig_lnd_acc_tws_acc.png`, `fig_lnd_acc_h2osoi_acc_case_difference.png` |
| **Anomaly RMSE maps** | `1b_atm`, `1b_ocn` | `fig_{atm,ocn}_rmse_{field}_rmse_{global,conus,difference,case_difference}.png` | `fig_atm_rmse_prect_rmse_global.png`, `fig_ocn_rmse_ohc700_rmse_case_difference.png` |
| **Land normalized RMSE** | `1b_lnd` | `fig_lnd_rmse_{field}_rmse[_{conus,case_difference}].png` | `fig_lnd_rmse_h2osoi_rmse.png` |
| **Direct RMSE comparison** | `1c_*` | `fig_rmse_compare_{field}_rmse_compare_{global,conus}.png`<br>`fig_rmse_compare_{field}_rmse_difference_compare_init{MM}.png` (atm/ocn), `..._rmse_difference_global_init{MM}.png` (land) | `fig_rmse_compare_prect_rmse_compare_global.png`, `fig_rmse_compare_prect_rmse_difference_compare_init05.png` |
| **Regional ACC / nRMSE** | `2a` | `fig_regional_acc_nrmse_{atm,ocn,lnd}_{field}_{region}.png` | `fig_regional_acc_nrmse_lnd_tws_global.png`, `fig_regional_acc_nrmse_ocn_sst_tropics.png` |
| **Probabilistic skill** | `1d_*` | `fig_{realm}_prob_{field}[_{nh,sh}]_{rpss,crpss,rocss_above,rocss_below,spread_ratio}[_case_difference,_conus].png`<br>`fig_{realm}_prob_{field}[_{nh,sh}]_{rank_histogram,reliability}.png`, `fig_{realm}_prob_{field}[_{nh,sh}]_paired_difference_{region}.png`<br>`fig_regional_prob_{realm}_{field}_{region}.png` | `fig_atm_prob_ts_rpss.png`, `fig_ice_prob_sic_nh_rpss_case_difference.png`, `fig_regional_prob_atm_ts_tropics.png` |
| **SST Indices** | `3a` | `fig_sst_index_{index}_{acc_skill,acc_skill_nmme1982_2010,time_series}.png` | `fig_sst_index_nino3_4_acc_skill.png`, `fig_sst_index_roni_time_series.png` |
| **SST / MOV / ELI Teleconnections** | `3b`, `4c`, `5b_atm`, `5b_ocn` | `fig_teleconnection_{index}_{VAR}_{correlation_reference_comparison,summary,taylor_diagram}.png` | `fig_teleconnection_Nino34_TREFHT_summary.png`, `fig_teleconnection_NAO_PRECT_taylor_diagram.png` |
| **Modes of Var** | `5a_atm`, `5a_ocn` | `fig_mov_{mode}_{skill,skill_nmme1982_2010,pc_time_series,eof_patterns_year{1,2},global_teleconnection_patterns_init{MM}}.png` | `fig_mov_nam_skill.png`, `fig_mov_pdo_pc_time_series.png` |
| **ELI Diagnostics** | `4a`, `4b` | `fig_eli_{metric}.png` | `fig_eli_multimodel_acc_nrmse_skill.png`, `fig_eli_multimodel_acc_nrmse_skill_nmme1982_2010.png` |
| **Initial Shock Evolution** | `6a` | `fig_shock_ts_{field}_{detail}.png` | `fig_shock_ts_prect_init05-init11_1980_2015_seasonal_absolute_normalized_change.png` |
| **Initial Shock Error** | `6b` | `fig_shock_error_{field}_{detail}.png` | `fig_shock_error_trefht_init1980-2018_clim1981-2010_monthly_normalized_rmse.png` |
| **Tropical Cyclones** | `7a`, `7b` | `fig_tc_{metric}[_{case}_{start}].png` | `fig_tc_leadtime_track_density_compare.png`, `fig_tc_track_density_enso_regression_enabled_e3sm_1980_2018.png` |

These figures are automatically cataloged by [`8_run_viewer_webpage.ipynb`](jupyter/8_run_viewer_webpage.ipynb) into `figures.json` and rendered into the interactive web viewer `index.html`.

## Installation

### Developer Installation (Conda Environment)
To install from source and set up a dedicated conda environment:

```bash
git clone https://github.com/E3SM-Project/ESP-Lab.git
cd ESP-Lab
conda env create --file environment.yml
conda activate esp-lab
pip install -e .
```

### Installation into Existing Conda Environment
To install ESP-Lab into an existing environment (such as `e3sm_analysis` on NERSC Perlmutter):

```bash
conda activate e3sm_analysis
cd ESP-Lab
pip install -e .
```

Install from source in editable mode (`pip install -e .`): the notebooks import the `workflows` package and read the reference index files under `external/` from the repository checkout. `7a_tc_method_analysis.ipynb` additionally needs `global-land-mask` (included in `environment.yml`; otherwise `pip install global-land-mask`).

Machine-specific data and output roots default to the NERSC E3SM paths; override them with the `ESP_LAB_*` environment variables described under [Data Organization](#data-organization--output-conventions).

### PyPI Package
The `esp-lab` package on PyPI is the upstream CESM ESP-Lab release (1.1.x); it does not contain the E3SM S2D extensions, workflows, or notebooks described here.

## Documentation & Links
- **Documentation**: [esp-lab.readthedocs.io](https://esp-lab.readthedocs.io/)
- **Repository**: [github.com/E3SM-Project/ESP-Lab](https://github.com/E3SM-Project/ESP-Lab)
- **Issue Tracker**: [github.com/E3SM-Project/ESP-Lab/issues](https://github.com/E3SM-Project/ESP-Lab/issues)
- **Upstream Project**: [CESM-ESPWG/ESP-Lab](https://github.com/CESM-ESPWG/ESP-Lab)

## Acknowledgments
This package builds on [ESP-Lab](https://github.com/CESM-ESPWG/ESP-Lab), developed by the NCAR Xdev Team for the CESM Earth System Prediction Working Group (CESM-ESPWG), principally by Teagan King with utilities from Stephen Yeager. Its original data-access and statistics modules and its packaging, documentation and CI layout are the foundation of this edition, and the CESM-SMYLE benchmark follows Yeager et al. (2022). We thank the ESP-Lab developers for making their work openly available.

> Yeager, S. G., et al. (2022). The Seasonal-to-Multiyear Large Ensemble (SMYLE) prediction system using the Community Earth System Model version 2. *Geoscientific Model Development*, 15, 6451–6493. https://doi.org/10.5194/gmd-15-6451-2022

The E3SM S2D extensions were developed for the Energy Exascale Earth System Model (E3SM) project, sponsored by the U.S. Department of Energy, Office of Science, Office of Biological and Environmental Research. The NMME cross-source comparison workflow was contributed by Sha Feng.

## Citation
A citation for the E3SM S2D edition is forthcoming. Please cite the original [ESP-Lab](https://github.com/CESM-ESPWG/ESP-Lab) as well.

## License
Apache License 2.0; see [`LICENSE`](LICENSE). The original ESP-Lab copyright notice is retained, and [`NOTICE`](NOTICE) records the origin of the code and the copyright for the E3SM extensions.

[codecov-badge]: https://img.shields.io/codecov/c/github/E3SM-Project/ESP-Lab/main.svg?logo=codecov
[codecov-link]: https://codecov.io/gh/E3SM-Project/ESP-Lab
[rtd-badge]: https://img.shields.io/readthedocs/esp-lab/latest.svg
[rtd-link]: https://esp-lab.readthedocs.io/en/latest/?badge=latest
[pypi-badge]: https://img.shields.io/pypi/v/esp-lab?logo=pypi
[pypi-link]: https://pypi.org/project/esp-lab/
[license-badge]: https://img.shields.io/github/license/E3SM-Project/ESP-Lab
[repo-link]: https://github.com/E3SM-Project/ESP-Lab
