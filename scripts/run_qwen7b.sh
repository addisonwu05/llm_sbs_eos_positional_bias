#!/bin/bash
# ======================================================
# Run Qwen2.5-7B-Instruct-Turbo, DEFAULT (non-interleaved) setting, on one case.
# 4 independent jobs (EoS/SbS x DP/PD) in parallel, one Together key per job.
# Resume-safe: run_experiment skips completed runs and stops at 30, so
# re-running after an interruption picks up exactly where it left off.
# Usage: bash scripts/run_qwen7b.sh [case_dir]   (default: cases/murder)
# ======================================================
set -u
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CASE_DIR="${1:-$REPO_DIR/cases/murder}"
M="Qwen/Qwen2.5-7B-Instruct-Turbo"
N=30
LOG_DIR="$CASE_DIR/logs"; mkdir -p "$LOG_DIR"

# ---- Load .env (spaced "KEY = VALUE" format) ----
while IFS='=' read -r key value; do
    [[ -z "$key" || "$key" == \#* ]] && continue
    key="${key// /}"; value="${value# }"
    [[ -z "$key" || -z "$value" ]] && continue
    export "$key=$value"
done < "$REPO_DIR/.env"

cd "$REPO_DIR"
echo "Starting Qwen-7B (default setting) on $CASE_DIR"

python3 eos.py --model "$M" --num_runs $N --case_dir "$CASE_DIR" --defend_then_prosecute --api_key "$Together_API_KEY_Qwen"    > "$LOG_DIR/qwen7b_eos_dp.log" 2>&1 &
python3 eos.py --model "$M" --num_runs $N --case_dir "$CASE_DIR"                          --api_key "$Together_API_KEY_Qwen_2"  > "$LOG_DIR/qwen7b_eos_pd.log" 2>&1 &
python3 sbs.py --model "$M" --num_runs $N --case_dir "$CASE_DIR" --defend_then_prosecute --api_key "$Together_API_KEY_Llama"   > "$LOG_DIR/qwen7b_sbs_dp.log" 2>&1 &
python3 sbs.py --model "$M" --num_runs $N --case_dir "$CASE_DIR"                          --api_key "$Together_API_KEY_Llama_2" > "$LOG_DIR/qwen7b_sbs_pd.log" 2>&1 &
wait
echo "ALL 4 QWEN-7B JOBS DONE ($CASE_DIR)"
