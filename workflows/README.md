# Workflow package layout

The `workflows` package contains high-level orchestration modules directly supporting the `jupyter/` analysis suite (0 through 8). Reusable calculations and data access primitives belong in `esp_lab`.

| Package | Supported Notebooks | Purpose |
|---|---|---|
| `leadtime_skill` | `1b_*`, `1c_*`, `1d_*_map`, `2a_*`, `2b_*` | RMSE maps and comparisons, probabilistic score caches and maps, monthly skill preparation, and regional skill summaries |
| `modes_of_variability` | `3a`, `4a`, `5a_atm`, `5a_ocn` | SST-index and ELI skill time series, modes-of-variability processing, EOF projection, cross-source (NMME) skill, and mode figures |
| `diagnostics` | `3b`, `4c`, `5b_atm`, `5b_ocn`, `6a_*`, `6b_*` | Teleconnections (`sst_teleconnections`, `mov_teleconnections`, `teleconnection_inputs`), initial-shock archive runners, and initial-condition checks |
| `tropical_cyclones` | `7a`, `7b` | Tropical-cyclone tracking inputs, track density, and lead-time TC diagnostics |

Each workflow package maintains configuration, discovery, preprocessing, diagnostics, and plotting together. Generated data, figures, and notebook checkpoints do not belong under this directory.
