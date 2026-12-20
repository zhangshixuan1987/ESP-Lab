#!/bin/bash
#SBATCH --job-name=esp_1d_prob
#SBATCH --qos=debug
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --constraint=cpu
#SBATCH --output=esp_1d_prob_%j.out
#
# Seasonal probabilistic skill (1d_atm/ocn/lnd/ice) for every field, on one node.
#
# Submit from the ESP-Lab checkout:
#   sbatch --account=<allocation> scripts/slurm/run_1d_prob_skill.slurm
#
# Every (notebook, field[, hemisphere]) runs as its own kernel in parallel; the
# 1a prepared caches must already exist. Figures go to the gallery root
# (env_paths.figure_root(); ESP_LAB_FIGURE_ROOT overrides it) and scores to
# <S2D_DIAG_ROOT>/<source>/leadtime_prob/; figures.json updates are serialized by a
# file lock. Executed notebooks and logs are written to RUN_DIR.
#
# Options (export before sbatch):
#   ESP_LAB_ROOT   checkout to run (default: submission directory)
#   PYTHON         interpreter of the analysis environment
#   RUNS           space-separated "realm:field[:hemisphere]" list (default: all)
#   RUN_DIR        executed notebooks and logs (default: $SCRATCH/esp_lab_1d/<jobid>)
set -euo pipefail

ESP_LAB_ROOT="${ESP_LAB_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PYTHON="${PYTHON:-/global/common/software/e3sm/zhan391/e3sm_analysis/bin/python}"
RUNS="${RUNS:-atm:TREFHT atm:TS atm:PRECT atm:PSL ocn:SST ocn:SSS ocn:OHC700 lnd:H2OSNO lnd:H2OSOI lnd:TWS ice:SIC:NH ice:SIC:SH}"
RUN_DIR="${RUN_DIR:-${SCRATCH:-/tmp}/esp_lab_1d/${SLURM_JOB_ID:-local}}"

cd "${ESP_LAB_ROOT}"
export PYTHONPATH="${ESP_LAB_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg
# Many kernels share the node: keep each one's numerical libraries to a few threads.
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p "${RUN_DIR}"
echo "ESP-Lab ${ESP_LAB_ROOT} ($(git rev-parse --short HEAD 2>/dev/null || echo unknown)); runs -> ${RUN_DIR}"

pids=()
names=()
for run in ${RUNS}; do
  IFS=: read -r realm field hemisphere <<< "${run}"
  name="1d_${realm}_${field}${hemisphere:+_${hemisphere}}"
  sets=(--set "field=${field}")
  if [[ -n "${hemisphere}" ]]; then sets+=(--set "HEMISPHERE=${hemisphere}"); fi
  "${PYTHON}" scripts/execute_notebook.py "jupyter/1d_${realm}_leadtime_prob_skill_map.ipynb" \
    "${sets[@]}" --output "${RUN_DIR}/${name}.ipynb" > "${RUN_DIR}/${name}.log" 2>&1 &
  pids+=($!)
  names+=("${name}")
done

failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "ok      ${names[$i]}"
  else
    echo "FAILED  ${names[$i]} (see ${RUN_DIR}/${names[$i]}.log)"
    failed=1
  fi
done

# Reconcile the gallery once all figures exist.
FIGURE_ROOT="$("${PYTHON}" -c 'from esp_lab import env_paths; print(env_paths.figure_root())')"
"${PYTHON}" scripts/generate_diagnostic_webpage.py --dir "${FIGURE_ROOT}" --discover
exit "${failed}"
