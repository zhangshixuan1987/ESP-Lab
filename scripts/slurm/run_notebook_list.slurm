#!/bin/bash
#SBATCH --nodes=1
#SBATCH --constraint=cpu
#
# Execute a list of workflow notebooks on one node, PARALLEL at a time.
#
# Each line of RUN_LIST is "<notebook> [NAME=VALUE ...]": the notebook (relative
# to the checkout) and its "change one line" overrides for
# scripts/execute_notebook.py. Blank lines and lines starting with # are skipped.
# Executed notebooks and logs go to RUN_DIR; the job fails if any run fails.
# Usually submitted by scripts/slurm/submit_all_workflows.sh.
#
# Options (export before sbatch):
#   RUN_LIST       file with one run per line (required)
#   ESP_LAB_ROOT   checkout to run (default: submission directory)
#   PYTHON         interpreter of the analysis environment
#   PARALLEL       runs executed at the same time (default: 4)
#   RUN_DIR        executed notebooks and logs (default: $SCRATCH/esp_lab_runs/<jobid>)
#   CELL_TIMEOUT   per-cell timeout in seconds (default: 21600)
set -uo pipefail

: "${RUN_LIST:?RUN_LIST must name a run-list file}"
# Without this check an unreadable list would run nothing and still exit 0.
if [[ ! -r "${RUN_LIST}" ]]; then
  echo "RUN_LIST ${RUN_LIST} is missing or unreadable" >&2
  exit 1
fi
ESP_LAB_ROOT="${ESP_LAB_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PYTHON="${PYTHON:-/global/common/software/e3sm/zhan391/e3sm_analysis/bin/python}"
PARALLEL="${PARALLEL:-4}"
RUN_DIR="${RUN_DIR:-${SCRATCH:-/tmp}/esp_lab_runs/${SLURM_JOB_ID:-local}}"
CELL_TIMEOUT="${CELL_TIMEOUT:-21600}"

cd "${ESP_LAB_ROOT}" || exit 1
export PYTHONPATH="${ESP_LAB_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg
# Several kernels share the node: keep each one's numerical libraries to a few threads.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "${RUN_DIR}"
echo "ESP-Lab ${ESP_LAB_ROOT} ($(git rev-parse --short HEAD 2>/dev/null || echo unknown)); list ${RUN_LIST}; runs -> ${RUN_DIR}"

run_one() {
  local notebook="$1"; shift
  local name sets=()
  name="$(basename "${notebook}" .ipynb)"
  for item in "$@"; do
    sets+=(--set "${item}")
    name+="_${item#*=}"
  done
  name="${name//[^A-Za-z0-9_.-]/_}"
  if "${PYTHON}" scripts/execute_notebook.py "${notebook}" "${sets[@]}" --timeout "${CELL_TIMEOUT}" \
      --output "${RUN_DIR}/${name}.ipynb" > "${RUN_DIR}/${name}.log" 2>&1; then
    echo "ok      ${name}"
  else
    echo "FAILED  ${name} (see ${RUN_DIR}/${name}.log)"
    return 1
  fi
}

failed=0
running=0
while read -r -a fields || [[ ${#fields[@]} -gt 0 ]]; do
  [[ ${#fields[@]} -eq 0 || "${fields[0]}" == \#* ]] && continue
  run_one "${fields[@]}" &
  running=$((running + 1))
  if (( running >= PARALLEL )); then
    wait -n || failed=1
    running=$((running - 1))
  fi
done < "${RUN_LIST}" || failed=1
while (( running > 0 )); do
  wait -n || failed=1
  running=$((running - 1))
done
exit "${failed}"
