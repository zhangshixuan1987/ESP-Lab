#!/bin/bash
# Submit every workflow notebook in jupyter/ for every field, mode and index,
# as dependent Slurm jobs (one CPU node each).
#
#   cd /path/to/ESP-Lab
#   ACCOUNT=<allocation> bash scripts/slurm/submit_all_workflows.sh
#
# Stage 0 (no dependencies): 0 (CESM-SMYLE benchmark)
# Stage A: 1a (lnd), 4a, 7a at once; 1a (atm/ocn/ice), 3a, 5a, 6a after
#          stage 0, because they read the benchmark it writes
# Stage B (after stage A):    1b, 1d, 2a, 3b, 4b + 4c, 5b, 6b, 7b
# Stage C: 1c after 1b; 2b after 1d
# Stage D (after all):        8 (gallery page)
# Later stages use afterany, so one failed run does not hold back the others;
# a run whose inputs are missing fails with its own message.
#
# Options (export before running):
#   ACCOUNT        Slurm account (required)
#   QOS            Slurm QOS (default: regular)
#   ESP_LAB_ROOT   checkout to run (default: current directory)
#   PYTHON         interpreter of the analysis environment
#   RUN_ROOT       run lists, executed notebooks and logs
#                  (default: $SCRATCH/esp_lab_all/<timestamp>)
#   DRY_RUN=1      write the run lists and print the sbatch commands only
set -euo pipefail

: "${ACCOUNT:?set ACCOUNT=<allocation>}"
QOS="${QOS:-regular}"
ESP_LAB_ROOT="${ESP_LAB_ROOT:-$PWD}"
PYTHON="${PYTHON:-/global/common/software/e3sm/zhan391/e3sm_analysis/bin/python}"
RUN_ROOT="${RUN_ROOT:-${SCRATCH:-/tmp}/esp_lab_all/$(date +%Y%m%d_%H%M%S)}"
DRY_RUN="${DRY_RUN:-0}"
SLURM_SCRIPT="${ESP_LAB_ROOT}/scripts/slurm/run_notebook_list.slurm"
mkdir -p "${RUN_ROOT}/lists"

ATM_FIELDS="TREFHT TS PRECT PSL"
OCN_FIELDS="SST SSS OHC700"
LND_FIELDS="H2OSNO H2OSOI TWS"
SST_INDICES="TNA TSA IOD Nino4 Nino3 Nino3.4 Nino12 AtlMDR PACWRAMPOOL AtlNino TNI ONI RONI"
ATM_MODES="NAM NAO SAM PNA NPO EA SCA PSA1 PSA2"
OCN_MODES="PDO NPGO AMO"
SST_TELE_VARS="TREFHT TS PRECT PSL SST H2OSNO H2OSOI TWS"
ELI_TELE_VARS="TREFHT TS PRECT PSL H2OSNO H2OSOI TWS"
MOV_TELE_VARS="TREFHT TS PRECT PSL SST H2OSNO H2OSOI"
J=jupyter

# list NAME: read run lines from stdin into lists/NAME.txt
list() { cat > "${RUN_ROOT}/lists/$1.txt"; }
each() { local prefix="$1"; shift; for value in "$@"; do echo "${prefix}${value}"; done; }

# submit NAME PARALLEL TIME [DEPENDENCY] -> prints the job id
submit() {
  local name="$1" parallel="$2" time="$3" dependency="${4:-}"
  local args=(--parsable --account="${ACCOUNT}" --qos="${QOS}" --time="${time}"
              --job-name="esp_${name}" --output="${RUN_ROOT}/${name}_%j.out"
              --export="ALL,RUN_LIST=${RUN_ROOT}/lists/${name}.txt,ESP_LAB_ROOT=${ESP_LAB_ROOT},PYTHON=${PYTHON},PARALLEL=${parallel},RUN_DIR=${RUN_ROOT}/${name}")
  [[ -n "${dependency}" ]] && args+=(--dependency="afterany:${dependency}")
  if [[ "${DRY_RUN}" == 1 ]]; then
    echo "sbatch ${args[*]} ${SLURM_SCRIPT}" >&2
    echo "dry_${name}"
  else
    sbatch "${args[@]}" "${SLURM_SCRIPT}"
  fi
}

# ---------------------------------------------------------------- stage A
list a_1a_atm < <(each "$J/1a_atm_leadtime_acc_skill_map.ipynb field=" ${ATM_FIELDS})
list a_1a_ocn < <(each "$J/1a_ocn_leadtime_acc_skill_map.ipynb field=" ${OCN_FIELDS})
list a_1a_lnd < <(each "$J/1a_lnd_leadtime_acc_skill_map.ipynb field=" ${LND_FIELDS})
list a_1a_ice < <(each "$J/1a_ice_leadtime_acc_skill_map.ipynb field=SIC HEMISPHERE=" NH SH)
# 3a runs one index at a time: the first builds the shared SST-index files.
list a_3a < <(each "$J/3a_sst_skill_ts.ipynb INDEX=" ${SST_INDICES})
list a_4a < <(echo "$J/4a_eli_skill_ts.ipynb")
list a_5a < <(each "$J/5a_atm_mov_analysis.ipynb selected_mode=" ${ATM_MODES}
              each "$J/5a_ocn_mov_analysis.ipynb selected_mode=" ${OCN_MODES})
list a_6a < <(each "$J/6a_atm_shock_ts.ipynb field=" ${ATM_FIELDS}
              each "$J/6a_ice_shock_ts.ipynb field=SIC DOMAIN=" arctic antarctic
              each "$J/6a_ocn_shock_ts.ipynb field=" ${OCN_FIELDS})
# TC outputs do not change; reuse them instead of the notebooks' overwrite default.
list a_7a < <(each "$J/7a_tc_method_analysis.ipynb OVERWRITE_OUTPUT=False case=" JRA55_FOSIRL Reanalysis)

# The benchmark must exist before the notebooks that read it start.
list s0_benchmark < <(echo "$J/0_run_cesm_smyle_benchmark.ipynb")
s0_benchmark="$(submit s0_benchmark 1 06:00:00)"

stage_a=("${s0_benchmark}")
stage_a+=("$(submit a_1a_atm 4 12:00:00 "${s0_benchmark}")")
stage_a+=("$(submit a_1a_ocn 3 12:00:00 "${s0_benchmark}")")
stage_a+=("$(submit a_1a_lnd 3 12:00:00)")
stage_a+=("$(submit a_1a_ice 3 12:00:00 "${s0_benchmark}")")
stage_a+=("$(submit a_3a 1 12:00:00 "${s0_benchmark}")")
stage_a+=("$(submit a_4a 1 06:00:00)")
stage_a+=("$(submit a_5a 4 12:00:00 "${s0_benchmark}")")
stage_a+=("$(submit a_6a 4 12:00:00 "${s0_benchmark}")")
stage_a+=("$(submit a_7a 2 12:00:00)")
after_a="$(IFS=:; echo "${stage_a[*]}")"

# ---------------------------------------------------------------- stage B
list b_1b < <(each "$J/1b_atm_leadtime_rmse_skill_map.ipynb field=" ${ATM_FIELDS}
              each "$J/1b_ocn_leadtime_rmse_skill_map.ipynb field=" ${OCN_FIELDS}
              each "$J/1b_lnd_leadtime_rmse_skill_map.ipynb field=" ${LND_FIELDS})
list b_1d < <(each "$J/1d_atm_leadtime_prob_skill_map.ipynb field=" ${ATM_FIELDS}
              each "$J/1d_ocn_leadtime_prob_skill_map.ipynb field=" ${OCN_FIELDS}
              each "$J/1d_lnd_leadtime_prob_skill_map.ipynb field=" ${LND_FIELDS}
              each "$J/1d_ice_leadtime_prob_skill_map.ipynb field=SIC HEMISPHERE=" NH SH)
list b_2a < <(each "$J/2a_atm_regional_leadtime_skill.ipynb FIELD=" ${ATM_FIELDS}
              each "$J/2a_ocn_regional_leadtime_skill.ipynb FIELD=" ${OCN_FIELDS}
              each "$J/2a_lnd_regional_leadtime_skill.ipynb FIELD=" ${LND_FIELDS}
              echo "$J/2a_ice_regional_leadtime_skill.ipynb FIELD=SIC")
list b_3b < <(each "$J/3b_sst_telecon.ipynb sst_index=Nino3.4 tel_var=" ${SST_TELE_VARS})
list b_4bc < <(echo "$J/4b_eli_diagnostics.ipynb"
               each "$J/4c_eli_telecon.ipynb upstream_index=ELI tel_var=" ${ELI_TELE_VARS})
list b_5b < <(for mode in ${ATM_MODES}; do each "$J/5b_atm_mov_telecon.ipynb mov_mode=${mode} tel_var=" ${MOV_TELE_VARS}; done
              for mode in ${OCN_MODES}; do each "$J/5b_ocn_mov_telecon.ipynb mov_mode=${mode} tel_var=" ${MOV_TELE_VARS}; done)
list b_6b < <(each "$J/6b_atm_shock_index.ipynb field=" ${ATM_FIELDS}
              each "$J/6b_ice_shock_index.ipynb field=SIC DOMAIN=" arctic antarctic
              each "$J/6b_ocn_shock_index.ipynb field=" ${OCN_FIELDS})
list b_7b < <(echo "$J/7b_tc_leadtime_analysis.ipynb OVERWRITE_OUTPUT=False")

stage_b=()
b_1b="$(submit b_1b 5 08:00:00 "${after_a}")"; stage_b+=("${b_1b}")
b_1d="$(submit b_1d 12 04:00:00 "${after_a}")"; stage_b+=("${b_1d}")
stage_b+=("$(submit b_2a 4 08:00:00 "${after_a}")")
stage_b+=("$(submit b_3b 4 08:00:00 "${after_a}")")
stage_b+=("$(submit b_4bc 4 08:00:00 "${after_a}")")
stage_b+=("$(submit b_5b 8 12:00:00 "${after_a}")")
stage_b+=("$(submit b_6b 4 08:00:00 "${after_a}")")
stage_b+=("$(submit b_7b 1 12:00:00 "${after_a}")")

# ---------------------------------------------------------------- stages C, D
list c_1c < <(each "$J/1c_atm_leadtime_rmse_compare.ipynb field=" ${ATM_FIELDS}
              each "$J/1c_ocn_leadtime_rmse_compare.ipynb field=" ${OCN_FIELDS}
              each "$J/1c_lnd_leadtime_rmse_compare.ipynb field=" ${LND_FIELDS})
c_1c="$(submit c_1c 5 08:00:00 "${b_1b}")"
list c_2b < <(each "$J/2b_atm_regional_probabilistic_skill.ipynb FIELD=" ${ATM_FIELDS}
              each "$J/2b_ocn_regional_probabilistic_skill.ipynb FIELD=" ${OCN_FIELDS}
              each "$J/2b_lnd_regional_probabilistic_skill.ipynb FIELD=" ${LND_FIELDS}
              each "$J/2b_ice_regional_probabilistic_skill.ipynb FIELD=SIC HEMISPHERE=" NH SH)
c_2b="$(submit c_2b 4 04:00:00 "${b_1d}")"

list d_viewer < <(echo "$J/8_run_viewer_webpage.ipynb")
all_jobs="$(IFS=:; echo "${stage_a[*]}:${stage_b[*]}:${c_1c}:${c_2b}")"
d_viewer="$(submit d_viewer 1 01:00:00 "${all_jobs}")"

echo "Run lists, executed notebooks and logs: ${RUN_ROOT}"
echo "Stage A: ${stage_a[*]}"
echo "Stage B: ${stage_b[*]}"
echo "Stage C: ${c_1c} ${c_2b}   Stage D: ${d_viewer}"
echo "Runs: $(cat "${RUN_ROOT}"/lists/*.txt | grep -cv '^\s*$')"
