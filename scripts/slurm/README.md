# NMME comparison Slurm template

`nmme_cross_source_test.slurm` runs the NMME comparison end to end with this
checkout. Run it with `bash` from a login node; it submits both steps:

```bash
export ESP_LAB_ROOT=/path/to/ESP-Lab          # checkout to test
export OUTPUT_ROOT=/path/to/your/test/output  # everything is written here
export SBATCH_ACCOUNT=<allocation>
bash scripts/slurm/nmme_cross_source_test.slurm
```

1. **Process** (array job, one task per NMME model):
   `scripts/run_process_modes_of_variability.py` builds each model's mode
   indices. Each model's lead-dependent drift is removed with that model's own
   climatology, and its anomalies are projected onto the fixed observed EOF
   (HadISST1.1 for SST modes, ERA5 for pressure modes).
2. **Render** (after step 1): `scripts/render_nmme_comparison.py` scores
   E3SM-FOSIRL, E3SM-Reanalysis and NMME over the NMME start years with the same
   skill function and draws ACC/nRMSE against lead.

E3SM products and the observed reference are read from `DIAG_ROOT`
(default `/global/cfs/cdirs/e3sm/S2S2D/s2d_diag`) and never written.

## NMME definition

* **Line:** skill of the equal-weight multi-model forecast. Each model's
  ensemble mean is formed first and the models are then averaged with one
  weight per model (as in Yeager et al.).
* **Band:** minimum to maximum of the individual models' skill. The legend
  gives the model count; leads where a model's forecast has ended are drawn
  lighter.
* **Years and models:** by default, May and November starts in 1982-2010 (the
  NMME hindcast period) and every model that has all of those starts with at
  least four members: 20 of the 23 archived models. The render step repeats the
  scores for 1991-2009, when all 23 models overlap, as a robustness check.

## Options

Export these before submitting to change the defaults:

| Variable | Default | Meaning |
|---|---|---|
| `MODES` | `PDO NPGO AMO` | modes to process and score |
| `INIT_MONTHS` | `5 11` | start months |
| `NMME_YEARS` | `1982 2010` | NMME start years for the main comparison |
| `NMME_MODELS` | `auto` | `auto`, or a list of model folder names |
| `SINGLE_MODEL` | empty | also draw one model alone (band = its members), e.g. `CMC1-CanCM3` |
| `CHECK_YEARS` | `1991 2009` | robustness-check years; empty skips it |
| `NMME_ROOT`, `DIAG_ROOT` | Perlmutter paths | archive and diagnostics roots |
| `PYTHON`, `E3SM_ENV_SCRIPT` | `python` on `PATH` | environment |

Pressure modes (NAO, PNA, ...) use NMME `prmsl`, which only the Canadian models
provide; models without it are skipped for those modes.

## Output

```
$OUTPUT_ROOT/nmme_models/<model>/NMME/modes_variability/...   per-model products
$OUTPUT_ROOT/figures/nmme_1982_2010/<mode>/                   main comparison
$OUTPUT_ROOT/figures/check_nmme_1991_2009/<mode>/             robustness check
$OUTPUT_ROOT/logs/                                            Slurm logs
```

Each comparison folder holds `<mode>_init<MM>_nmme<years>_skill.{nc,csv,png}`;
the NetCDF attributes list the models used and any model left out, with the
reason.

# Probabilistic skill (1d) Slurm job

`run_1d_prob_skill.slurm` runs the four `1d_*_leadtime_prob_skill_map` notebooks for
every field on one CPU node: each `realm:field[:hemisphere]` is its own kernel,
run in parallel with `scripts/execute_notebook.py`, which overrides the notebook's
"change one line" settings (`--set field=PSL --set HEMISPHERE=SH`) without editing
it. Run `1a` for each field first. Gallery updates from the parallel runs are
serialized by a lock on `figures.json`, and the page is rebuilt once at the end.
Run the matching `2b` notebooks afterward for regional curves and paired source
differences, or use the all-workflows launcher below to schedule both stages.

```bash
cd /path/to/ESP-Lab
sbatch --account=<allocation> scripts/slurm/run_1d_prob_skill.slurm
# a subset, e.g. after a fix to the atmosphere notebook:
RUNS="atm:TS atm:PSL" sbatch --account=<allocation> scripts/slurm/run_1d_prob_skill.slurm
```

The script is plain bash (the `#SBATCH` lines are comments), so it also runs on an
interactive node, e.g. while editing a notebook:

```bash
salloc --qos=interactive --constraint=cpu --nodes=1 --time=01:00:00 --account=<allocation>
bash scripts/slurm/run_1d_prob_skill.slurm          # on the allocated node
# or in one step from a login node:
salloc --qos=interactive --constraint=cpu --nodes=1 --time=01:00:00 --account=<allocation> \
    srun --ntasks=1 --cpus-per-task=256 bash scripts/slurm/run_1d_prob_skill.slurm
```

| Variable | Default | Meaning |
|---|---|---|
| `RUNS` | every field of the four notebooks | `realm:field[:hemisphere]` list |
| `RUN_DIR` | `$SCRATCH/esp_lab_1d/<jobid>` | executed notebooks and per-run logs |
| `PYTHON` | e3sm_analysis environment | interpreter (needs nbconvert and a `python3` kernel) |
| `ESP_LAB_FIGURE_ROOT`, `ESP_LAB_S2D_DIAG_ROOT` | production roots | test roots for a trial run |

# All workflow notebooks

`submit_all_workflows.sh` submits every notebook in `jupyter/` for every field,
mode and index as dependent jobs (one CPU node each), using
`run_notebook_list.slurm` to run a list of notebooks in parallel with
`scripts/execute_notebook.py`:

```bash
cd /path/to/ESP-Lab
ACCOUNT=<allocation> bash scripts/slurm/submit_all_workflows.sh
```

| Stage | Notebooks | Starts after |
|---|---|---|
| A | `0`, `1a` (atm/ocn/lnd/ice), `3a`, `4a`, `5a`, `6a`, `7a` | — |
| B | `1b`, `1d`, `2a`, `3b`, `4b` + `4c`, `5b`, `6b`, `7b` | stage A |
| C | `1c`, `2b` | `1b` for `1c`; `1d` for `2b` |
| D | `8` (gallery page) | everything |

Later stages use `afterany`, so a failed run does not hold back the rest. `3b`
runs Niño3.4 with every teleconnection variable and `4c` ELI with every
variable; `7a`/`7b` run with `OVERWRITE_OUTPUT=False` so existing TC outputs are
reused. Run lists, executed notebooks and logs go to `RUN_ROOT` (default
`$SCRATCH/esp_lab_all/<timestamp>`); `QOS` (default `regular`) and `DRY_RUN=1`
(write the lists and print the `sbatch` commands only) are optional.
