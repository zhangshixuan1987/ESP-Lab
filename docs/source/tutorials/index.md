# Analysis Notebooks

The primary analysis suite for ESP-Lab lives in the [`jupyter/`](https://github.com/E3SM-Project/ESP-Lab/tree/main/jupyter) directory of the repository.
These notebooks cover the full E3SM S2D diagnostic workflow from data preprocessing through
skill evaluation, modes-of-variability analysis, and interactive diagnostics viewing.

Edit `REGIONS` (bounds, surface masks, and labels) and `FIGURE_SETTINGS` in each
`2a` or `2b` notebook's Settings cell. The shared drivers use these inputs
without fallback values. `2b` reads per-start-year score caches from `1d` for
the same field and scoring settings; it does not recompute the scores.

## Active Notebook Suite

The refactored `1a_*`, `1b_*`, and `1c_*` families separate ACC, anomaly-based RMSE maps, and direct raw-value RMSE comparisons, respectively, with `atm`, `lnd`, and `ocn` variants. Atmosphere and ocean workflows can compare against CESM-SMYLE; land workflows compare E3SM cases against a configured land reference. Land `1b` reuses or computes the same normalized-RMSE skill caches as land `1a`. Land `1c` requires an absolute-value reference: the C3S TWSA anomaly product used for `TWS` is suitable for `1a`/`1b`, so for `TWS` `1c` prepares its inputs but skips the direct-RMSE cells with a message.

Fields without a CESM-SMYLE benchmark (ocean `SSS` and `OHC700`, and all land fields) show the E3SM cases only. Every `1a` and `1b` notebook also draws a **case-difference** figure: each E3SM experiment minus a selected control case (`ACC_DIFFERENCE_CONTROL` / `RMSE_DIFFERENCE_CONTROL`, default `E3SM-Reanalysis`).

| Notebook | Focus Area | Description |
|---|---|---|
| `0_run_cesm_smyle_benchmark.ipynb` | Benchmark Data | Dask-distributed preprocessing of CESM-SMYLE hindcasts |
| `1a_atm_leadtime_acc_skill_map.ipynb` | Atmospheric Skill | Lead-time anomaly correlation coefficient (ACC) maps |
| `1a_lnd_leadtime_acc_skill_map.ipynb` | Land Skill | Land lead-time ACC maps (H2OSNO, H2OSOI, TWS) |
| `1a_ocn_leadtime_acc_skill_map.ipynb` | Ocean Skill | Ocean lead-time ACC maps (SST, SSS, OHC700) |
| `1b_atm_leadtime_rmse_skill_map.ipynb` | Error Maps | Anomaly RMSE skill maps (atmosphere: TREFHT, TS, PRECT, PSL) |
| `1b_ocn_leadtime_rmse_skill_map.ipynb` | Error Maps | Anomaly RMSE skill maps (ocean: SST, SSS, OHC700) |
| `1b_lnd_leadtime_rmse_skill_map.ipynb` | Error Maps | Normalized RMSE skill maps with a CONUS zoom (land: H2OSNO, H2OSOI, TWS) |
| `1c_atm_leadtime_rmse_compare.ipynb` | Model Comparison | Direct (bias-inclusive) RMSE and significance-tested model differences (atmosphere) |
| `1c_ocn_leadtime_rmse_compare.ipynb` | Model Comparison | Direct (bias-inclusive) RMSE and significance-tested model differences (ocean: SST, SSS, OHC700) |
| `1c_lnd_leadtime_rmse_compare.ipynb` | Model Comparison | Direct-RMSE comparison between E3SM land cases, global and CONUS (absolute-value reference required; skipped for TWS) |
| `1d_atm_leadtime_prob_skill_map.ipynb` | Probabilistic Skill Maps | Per-year ensemble scores, maps (tercile RPSS, CRPSS, ROCSS, spread/RMSE), rank histograms and reliability diagrams (atmosphere; E3SM and CESM-SMYLE) |
| `1d_ocn_leadtime_prob_skill_map.ipynb` | Probabilistic Skill Maps | The same for SST, SSS and OHC700 (CESM-SMYLE for SST) |
| `1d_lnd_leadtime_prob_skill_map.ipynb` | Probabilistic Skill Maps | The same for H2OSNO, H2OSOI and TWS, with a CONUS RPSS zoom |
| `1d_ice_leadtime_prob_skill_map.ipynb` | Probabilistic Skill Maps | The same for sea-ice concentration on Arctic and Antarctic polar caps |
| `2a_atm_regional_leadtime_skill.ipynb` | Regional Skill | Regional ACC and nRMSE versus lead (seasonal rows from 1a_atm, monthly ALL-init row) for TREFHT, TS, PRECT and PSL; E3SM and CESM-SMYLE |
| `2a_lnd_regional_leadtime_skill.ipynb` | Regional Skill | Regional ACC and nRMSE versus lead for TWS, H2OSNO and H2OSOI (from 1a_lnd) |
| `2a_ocn_regional_leadtime_skill.ipynb` | Regional Skill | Regional ACC and nRMSE versus lead for SST, SSS and OHC700 (from 1a_ocn); CESM-SMYLE for SST |
| `2a_ice_regional_leadtime_skill.ipynb` | Regional Skill | Arctic and Antarctic ACC and nRMSE versus lead for sea-ice concentration (from 1a_ice) |
| `2b_atm_regional_probabilistic_skill.ipynb` | Regional Probabilistic Skill | Regional curves and paired source differences for TREFHT, TS, PRECT and PSL (from 1d_atm) |
| `2b_lnd_regional_probabilistic_skill.ipynb` | Regional Probabilistic Skill | The same for TWS, H2OSNO and H2OSOI (from 1d_lnd) |
| `2b_ocn_regional_probabilistic_skill.ipynb` | Regional Probabilistic Skill | The same for SST, SSS and OHC700 (from 1d_ocn) |
| `2b_ice_regional_probabilistic_skill.ipynb` | Regional Probabilistic Skill | The same for Arctic or Antarctic sea-ice concentration (from 1d_ice) |
| `3a_sst_skill_ts.ipynb` | Ocean Skill | SST index skill time series (E3SM, CESM-SMYLE, NMME) |
| `3b_sst_telecon.ipynb` | Teleconnections | Sea surface temperature teleconnection diagnostics |
| `4a_eli_skill_ts.ipynb` | Tropical Pacific | Equatorial Longitude Index (ELI) skill time series |
| `4b_eli_diagnostics.ipynb` | ELI Diagnostics | Native & regridded ELI diagnostics across starts |
| `4c_eli_telecon.ipynb` | Teleconnections | ELI precipitation and temperature teleconnections |
| `5a_atm_mov_analysis.ipynb` | Modes of Variability | Extratropical atmospheric modes (NAM, NAO, SAM, PNA, NPO, EA, SCA, PSA1, PSA2; sea-level pressure) |
| `5a_ocn_mov_analysis.ipynb` | Modes of Variability | Ocean-coupled modes (PDO, NPGO, AMO; SST) |
| `5b_atm_mov_telecon.ipynb` | Teleconnections | Teleconnection patterns of the extratropical atmospheric modes |
| `5b_ocn_mov_telecon.ipynb` | Teleconnections | Teleconnection patterns of the ocean-coupled modes |
| `6a_atm_shock_ts.ipynb` | Initialization Shock | Atmosphere: lead-year drift and initialization shock of global-mean TS, TREFHT, PRECT, PSL (E3SM, CESM-SMYLE) |
| `6a_ice_shock_ts.ipynb` | Initialization Shock | Sea ice: lead-year drift and initialization shock of Arctic and Antarctic sea-ice area (E3SM) |
| `6a_ocn_shock_ts.ipynb` | Initialization Shock | Ocean: lead-year drift and initialization shock of global-ocean SST, SSS and OHC700 (E3SM; CESM-SMYLE for SST) |
| `6b_atm_shock_index.ipynb` | Shock Indices | Atmosphere: monthly standardized RMSE/MAE by lead month |
| `6b_ice_shock_index.ipynb` | Shock Indices | Sea ice: monthly standardized RMSE/MAE of Arctic and Antarctic sea-ice area by lead month |
| `6b_ocn_shock_index.ipynb` | Shock Indices | Ocean: monthly standardized RMSE/MAE of global-ocean SST, SSS and OHC700 by lead month |
| `7a_tc_method_analysis.ipynb` | Tropical Cyclones | TempestExtremes tracking method and parameter comparison |
| `7b_tc_leadtime_analysis.ipynb` | Tropical Cyclones | TC lead-time density, IBTrACS comparison, and ENSO regression |
| `8_run_viewer_webpage.ipynb` | Gallery Webpage | Interactive HTML diagnostics viewer generator |

## Interactive Web Portal

All figures generated by this suite can be explored on the [Live E3SM-S2D Diagnostics Portal](https://portal.nersc.gov/cfs/e3sm/zhan391/e3sm-s2d_diag/) (see the [Diagnostics Gallery](../gallery.md) for an overview and example figures), featuring a one-page button matrix (one row per field or index, one button per figure type), teleconnection driver-mode filtering, and pop-out image modals.

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/E3SM-Project/ESP-Lab.git
   cd ESP-Lab
   ```
2. Activate or create the conda environment (see [Installation](../how-to/install-esp-lab.md)).
3. Launch JupyterLab or JupyterHub and navigate to the `jupyter/` directory.
4. Run notebooks in order (0 → 8). Choose the field, index, or mode in the configuration cell at the top of each notebook; data and output roots come from `esp_lab.env_paths` (override with the `ESP_LAB_*` environment variables).
5. Each notebook's run-control block (`derivation_mode = "auto" | "rebuild" | "require"` and `recompute_*` flags) decides whether caches are reused or recomputed.
6. Run `8_run_viewer_webpage.ipynb` last to rebuild the web gallery.
