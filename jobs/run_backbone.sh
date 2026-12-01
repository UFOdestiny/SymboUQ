#!/usr/bin/env bash
#SBATCH --job-name=symbouq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200gb
#SBATCH --time=6-23:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=%x_%j.log
# Run from the checkout root with bash or sbatch. Stage 0 prepares model
# weights and datasets. The judge runs locally and DARC writes per-target reports.
set -euo pipefail
usage() { echo "Usage: bash jobs/run_backbone.sh {mistral|llama|gemma|qwen}"; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# -eq 1 ]]; then
    RUN_TAG="$1"
    case "$RUN_TAG" in
        mistral) MODEL_NAME="Mistral-7B-Instruct-v0.3" ;;
        llama) MODEL_NAME="Llama-3.1-8B-Instruct" ;;
        gemma) MODEL_NAME="gemma-2-9b-it" ;;
        qwen) MODEL_NAME="Qwen3-8B" ;;
        *) usage >&2; exit 2 ;;
    esac
elif [[ $# -ne 0 || -z ${MODEL_NAME:-} || -z ${RUN_TAG:-} ]]; then
    usage >&2
    exit 2
fi
export MODEL_NAME RUN_TAG
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "${SCRIPT_DIR}/common.sh" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    SCRIPT_DIR="${SLURM_SUBMIT_DIR}/jobs"
fi
cd "${SCRIPT_DIR}/.."

export DATASET_NAME="StepGame"
export JUDGE_MODEL_NAME="Qwen3-1.7B"
export CACHE_SUBDIR="constraint_guided_${RUN_TAG}"

# --- scaled sample sizes (5k / 2k / 3k) ---
export GEN_MAX_TRAIN="${GEN_MAX_TRAIN:-5000}"
export GEN_MAX_VAL="${GEN_MAX_VAL:-2000}"
export GEN_MAX_TEST="${GEN_MAX_TEST:-3000}"
export GEN_MAX_OOD="${GEN_MAX_OOD:-3000}"
export GEN_MAX_OOD_VAL="${GEN_MAX_OOD_VAL:-2000}"

export CALIBRATE="${CALIBRATE:-standard}"
export STRUCT_CALIB_C="${STRUCT_CALIB_C:-0.01}"
export TRAIN_EPOCHS="${TRAIN_EPOCHS:-30}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
export TRAIN_LEARNING_RATE="${TRAIN_LEARNING_RATE:-0.0002}"

# Candidate scorers trained on the StepGame cache.
ALL_HEAD_TYPES=(constraint_no_conflict Constraint-Only Neural-Seq Constraint UHead Factoscope MLP)
# Final headline lineup: StepGame(ID) + SpaRTQA, SpaRTUN, SpaceNLI, SpaRP (OOD).
OOD_LIST=(spartqa SpaRTUN SpaceNLI SpaRP_PS3)
DARC_BASELINES="Constraint-Rule,CCP,MCP,Perplexity,Token Entropy"

source "${SCRIPT_DIR}/common.sh"
setup_environment
detect_gpus
export MODEL_PATH="${MODELS_ROOT}/${MODEL_NAME}"
export JUDGE_MODEL_PATH="${MODELS_ROOT}/${JUDGE_MODEL_NAME}"
source "${SCRIPT_DIR}/stages.sh"
if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
    OOD_DATASETS=("${OOD_LIST[@]}")
    run_phase0
fi
export DATASET_PATH="$(_ood_dataset_path "${DATASET_NAME}")"
ID_CACHE="${CACHE_DIR}"
mkdir -p "${LOGS_ROOT}/data" "${LOGS_ROOT}/train" "${LOGS_ROOT}/eval" "${RESULTS_ROOT}/train"

echo "########################################################"
echo "### run_backbone start $(date)"
echo "### backbone : ${MODEL_NAME}"
echo "### tag      : ${RUN_TAG}   namespace: ${CACHE_SUBDIR}"
echo "### cache    : ${ID_CACHE}"
echo "### sizes: train=${GEN_MAX_TRAIN} val=${GEN_MAX_VAL} test=${GEN_MAX_TEST} ood=${GEN_MAX_OOD}/${GEN_MAX_OOD_VAL}"
echo "########################################################"

echo "===== STAGE 1: data (ID) $(date) ====="
run_phase1 "train,validation,test" "${GEN_MAX_TRAIN},${GEN_MAX_VAL},${GEN_MAX_TEST}"

echo "===== STAGE 2: train heads $(date) ====="
for ht in "${ALL_HEAD_TYPES[@]}"; do
    out="${RESULTS_ROOT}/train/${ht}"
    if [[ -f "${out}/final_model/head_weights.pth" ]]; then echo "[SKIP] train ${ht}"; continue; fi
    mkdir -p "${out}"
    echo "[TRAIN] ${ht} $(date)"
    CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "${PYTHON_BIN}" scripts/train.py \
        --head_type "${ht}" --cache_dir "${ID_CACHE}" --output_dir "${out}" \
        --num_epochs "${TRAIN_EPOCHS}" --batch_size "${TRAIN_BATCH_SIZE}" \
        --learning_rate "${TRAIN_LEARNING_RATE}" --loss_type balanced_bce --trace_loss_weight 0.5 \
        > "${LOGS_ROOT}/train/train_${ht}.log" 2>&1
done

echo "===== STAGE 3: ID eval $(date) ====="
for ht in "${ALL_HEAD_TYPES[@]}"; do
    out="${RESULTS_ROOT}/eval/${ht}"
    [[ -f "${out}/evaluation_report.json" ]] && { echo "[SKIP] eval ${ht}"; continue; }
    eval_head "${ht}" "${ID_CACHE}" "${out}"
done
[[ -f "${RESULTS_ROOT}/eval/baselines/combined_evaluation.json" ]] || \
    eval_baselines "${ID_CACHE}" "${RESULTS_ROOT}/eval/baselines"

echo "===== STAGE 4: OOD $(date) ====="
for ood in "${OOD_LIST[@]}"; do
    echo "---------- OOD ${ood} $(date) ----------"
    prepare_ood_cache "${ood}"
    ood_cache="$(_ood_cache_dir "${ood}")"
    for sp in validation test; do
        "${PYTHON_BIN}" scripts/rebuild_constraint_cache.py --cache_dir "${ood_cache}" --split "${sp}" \
            >> "${LOGS_ROOT}/data/rebuild_ood_${ood}.log" 2>&1
    done
    if ! cache_split_ready "${ood_cache}" "test" || ! cache_split_ready "${ood_cache}" "validation"; then
        echo "[FAIL] ${ood}: cache not ready"; exit 1
    fi
    for ht in "${ALL_HEAD_TYPES[@]}"; do
        out="${RESULTS_ROOT}/eval_ood/${ood}/${ht}"
        [[ -f "${out}/evaluation_report.json" ]] && { echo "[SKIP] ${ood}/${ht}"; continue; }
        eval_head "${ht}" "${ood_cache}" "${out}"
    done
    [[ -f "${RESULTS_ROOT}/eval_ood/${ood}/baselines/combined_evaluation.json" ]] || \
        eval_baselines "${ood_cache}" "${RESULTS_ROOT}/eval_ood/${ood}/baselines"
done

echo "===== STAGE 5: val_scores for DARC $(date) ====="
for ds in StepGame "${OOD_LIST[@]}"; do
    if [[ "${ds}" == "StepGame" ]]; then cache="${ID_CACHE}"; else cache="$(_ood_cache_dir "${ds}")"; fi
    [[ -d "${cache}/validation" ]] || { echo "[FAIL] ${ds}: no val cache"; exit 1; }
    dname="${ds}"
    for ht in "${ALL_HEAD_TYPES[@]}"; do
        hp="${RESULTS_ROOT}/train/${ht}/final_model"
        [[ -f "${hp}/head_weights.pth" ]] || { echo "[FAIL] ${ht} not trained"; exit 1; }
        out="${RESULTS_ROOT}/val_scores/${dname}/${ht}"
        [[ -f "${out}/evaluation_report.json" ]] && { echo "[SKIP] val ${ds}/${ht}"; continue; }
        mkdir -p "${out}"
        CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "${PYTHON_BIN}" scripts/evaluate.py \
            --head_path "${hp}" --cache_dir "${cache}" --output_dir "${out}" \
            --split validation --batch_size "${TRAIN_BATCH_SIZE}" \
            --calibrate "${CALIBRATE}" --struct_calib_C "${STRUCT_CALIB_C}" \
            > "${LOGS_ROOT}/eval/val_${ds}_${ht}.log" 2>&1
    done
    bout="${RESULTS_ROOT}/val_scores_baselines/${dname}"
    if [[ ! -f "${bout}/combined_evaluation.json" ]]; then
        mkdir -p "${bout}"
        CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "${PYTHON_BIN}" scripts/evaluate.py \
            --cache_dir "${cache}" --output_dir "${bout}" --split validation \
            --eval_baselines --baselines "${DARC_BASELINES}" --batch_size "${TRAIN_BATCH_SIZE}" \
            --calibrate "${CALIBRATE}" --struct_calib_C "${STRUCT_CALIB_C}" \
            > "${LOGS_ROOT}/eval/val_${ds}_baselines.log" 2>&1
    fi
done

echo "===== STAGE 6: DARC $(date) ====="
"${PYTHON_BIN}" scripts/darc.py \
    --results_root "${RESULTS_ROOT}" \
    --cache_root "${CACHE_ROOT}/cached_features" \
    --cache_subdir "${CACHE_SUBDIR}" \
    --model "${MODEL_NAME}" \
    --out_subdir DARC \
    --datasets "id:StepGame,spartqa:spartqa,SpaRTUN:SpaRTUN,SpaceNLI:SpaceNLI,SpaRP_PS3:SpaRP_PS3" \
    2>&1 | tee "${LOGS_ROOT}/eval/darc.log"
