#!/usr/bin/env bash
# Data preparation and scoring stages used by run_backbone.sh.

download_model() {
    local repo_id="$1" local_name="$2" force="${3:-0}"
    echo "  Downloading model ${repo_id} -> ${local_name}"
    local flag=""; [[ "${force}" == "1" ]] && flag="--force"
    "${PYTHON_BIN:-python}" scripts/prepare.py model --repo_id "${repo_id}" --local_name "${local_name}" ${flag} \
        2>&1 | tee "${LOGS_ROOT}/download/model_${local_name}.log"
    return ${PIPESTATUS[0]}
}

download_dataset() {
    local repo_id="$1" local_name="$2" force="${3:-0}"
    local dir="${DATASETS_ROOT}/${local_name}"
    if [[ "${force}" != "1" && -d "${dir}/hf_dataset" && -f "${dir}/dataset_info.json" ]]; then echo "  [SKIP] ${local_name}"; return 0; fi
    echo "  Downloading dataset ${repo_id} -> ${local_name}"
    local flag=""; [[ "${force}" == "1" ]] && flag="--force"
    local subset=()
    if [[ "${local_name}" == "SpaRP_PS3" ]]; then subset=(--subset "SpaRP-PS3 (StepGame-Ext-01)"); fi
    "${PYTHON_BIN:-python}" scripts/prepare.py dataset --repo_id "${repo_id}" --local_name "${local_name}" "${subset[@]}" ${flag} \
        2>&1 | tee "${LOGS_ROOT}/download/dataset_${local_name}.log"
    return ${PIPESTATUS[0]}
}

_lookup() {  # _lookup <local_name> <array-name>
    local target="$1"; shift
    local entry
    for entry in "$@"; do
        [[ "${entry%%:*}" == "${target}" ]] && { echo "${entry#*:}"; return 0; }
    done
    echo ""; return 1
}

run_phase0() {
    print_step "Phase 0: Download Models & Datasets"
    local fail=0
    declare -A models=(["${MODEL_NAME}"]=1)
    [[ -n "${JUDGE_MODEL_NAME:-}" ]] && models["${JUDGE_MODEL_NAME}"]=1
    declare -A datasets=(["${DATASET_NAME}"]=1)
    for ood in "${OOD_DATASETS[@]:-}"; do [[ -n "${ood}" ]] && datasets["${ood}"]=1; done

    echo "--- Models ---"
    for m in "${!models[@]}"; do
        local repo; repo=$(_lookup "${m}" "${DOWNLOAD_MODELS[@]}")
        [[ -z "${repo}" ]] && { echo "  [WARN] no repo for model ${m}"; fail=$((fail+1)); continue; }
        download_model "${repo}" "${m}" "${FORCE_DOWNLOAD:-0}" || fail=$((fail+1))
    done
    echo "--- Datasets ---"
    for d in "${!datasets[@]}"; do
        local repo; repo=$(_lookup "${d}" "${DOWNLOAD_DATASETS[@]}")
        [[ -z "${repo}" ]] && { echo "  [WARN] no repo for dataset ${d}"; fail=$((fail+1)); continue; }
        download_dataset "${repo}" "${d}" "${FORCE_DOWNLOAD:-0}" || fail=$((fail+1))
    done
    return ${fail}
}

###############################################################################
# Phase 1: generate and judge
###############################################################################
run_generation() {
    local splits="${1:-train,validation,test}"
    local max_samples="${2:-${GEN_MAX_TRAIN},${GEN_MAX_VAL},${GEN_MAX_TEST}}"
    local gen_log="${LOGS_ROOT}/data/generate_${DATASET_NAME}.log"

    if cache_splits_ready "${CACHE_DIR}" "${splits}"; then
        echo "  [SKIP] Generation cache complete for ${splits}."
    else
        "${PYTHON_BIN:-python}" scripts/generate.py \
            --dataset "${DATASET_NAME}" \
            --split "${splits}" \
            --max_samples "${max_samples}" \
            --max_new_tokens "${GEN_MAX_NEW_TOKENS:-768}" \
            --backend "${BACKEND:-vllm}" \
            --model_path "${MODEL_PATH}" \
            --dataset_path "${DATASET_PATH}" \
            --cache_dir "${CACHE_DIR}" \
            --batch_size "${GEN_BATCH_SIZE:-32}" \
            --free_form_batch_size "${FREE_FORM_GEN_BATCH_SIZE:-8}" \
            --skip_existing \
            2>&1 | tee "${gen_log}"
        [[ ${PIPESTATUS[0]} -ne 0 ]] && { echo "  [FAILED] Generation"; return 1; }
    fi

    return 0
}

run_judge() {
    local splits="${1:-train,validation,test}"
    "${PYTHON_BIN:-python}" scripts/judge.py \
        --cache_dir "${CACHE_DIR}" --split "${splits}" \
        --judge_model "${JUDGE_MODEL_PATH}" --judge_backend "${BACKEND:-vllm}" \
        --judge_max_new_tokens "${JUDGE_MAX_NEW_TOKENS:-512}" \
        2>&1 | tee "${LOGS_ROOT}/data/judge_${DATASET_NAME}.log"
    return ${PIPESTATUS[0]}
}

run_phase1() {
    local splits="${1:-train,validation,test}"
    local max_samples="${2:-${GEN_MAX_TRAIN},${GEN_MAX_VAL},${GEN_MAX_TEST}}"
    local t0; t0=$(date +%s)
    print_step "Phase 1: Generate & Cache Features"
    run_generation "${splits}" "${max_samples}" || return $?
    echo ""
    print_step "Phase 1.5: LLM-as-Judge (claim + trace labels)"
    if should_run_judge_for_splits "${CACHE_DIR}" "${splits}" "phase1"; then
        run_judge "${splits}"
    else
        echo "  [SKIP] Judge: all splits below pending threshold."
    fi
    if [[ "${REBUILD_CONSTRAINT_CACHE:-1}" == "1" ]]; then
        print_step "Phase 1.6: Rebuild Native Constraint View"
        "${PYTHON_BIN:-python}" scripts/rebuild_constraint_cache.py \
            --cache_dir "${CACHE_DIR}" --split "${splits}"
    fi
    if [[ "${RUN_LEAKAGE_AUDIT:-1}" == "1" ]]; then
        print_step "Phase 1.7: Fail-Closed Leakage Audit"
        "${PYTHON_BIN:-python}" scripts/leakage_audit.py \
            --cache_dir "${CACHE_DIR}" --splits "${splits}" \
            --output "${LOGS_ROOT}/data/leakage_audit_${DATASET_NAME}.json"
    fi
    echo "Phase 1 completed in $(format_duration $(( $(date +%s) - t0 )))."
}

eval_head() {
    local head_type="$1" cache_dir="${2:-${CACHE_DIR}}" out_dir="$3"
    local log="${LOGS_ROOT}/eval/eval_$(basename "${out_dir}").log"
    mkdir -p "${out_dir}" "${LOGS_ROOT}/eval"
    if [[ ! -d "${RESULTS_ROOT}/train/${head_type}/final_model" ]]; then
        echo "  [SKIP] no trained model for ${head_type}"; return 1
    fi
    CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "${PYTHON_BIN:-python}" scripts/evaluate.py \
        --head_path "${RESULTS_ROOT}/train/${head_type}/final_model" \
        --cache_dir "${cache_dir}" --output_dir "${out_dir}" \
        --split test --batch_size "${TRAIN_BATCH_SIZE:-128}" \
        --calibrate "${CALIBRATE:-standard}" --struct_calib_C "${STRUCT_CALIB_C:-0.01}" \
        2>&1 | tee "${log}"
    return ${PIPESTATUS[0]}
}

eval_baselines() {
    local cache_dir="${1:-${CACHE_DIR}}" out_dir="$2"
    mkdir -p "${out_dir}" "${LOGS_ROOT}/eval"
    CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" "${PYTHON_BIN:-python}" scripts/evaluate.py \
        --cache_dir "${cache_dir}" --output_dir "${out_dir}" \
        --split test --eval_baselines --baselines "${DARC_BASELINES}" --batch_size "${TRAIN_BATCH_SIZE:-128}" \
        --calibrate "${CALIBRATE:-standard}" --struct_calib_C "${STRUCT_CALIB_C:-0.01}" \
        2>&1 | tee "${LOGS_ROOT}/eval/eval_$(basename "${out_dir}")_baselines.log"
    return ${PIPESTATUS[0]}
}

# OOD cache dir mirrors the ID layout under CACHE_ROOT.
_ood_cache_dir() {
    local ood="$1"
    if [[ -n "${CACHE_SUBDIR}" ]]; then
        echo "${CACHE_ROOT}/cached_features/${CACHE_SUBDIR}/${ood}/${MODEL_NAME}"
    else
        echo "${CACHE_ROOT}/cached_features/${ood}/${MODEL_NAME}"
    fi
}

_ood_dataset_path() {
    local ood="$1"
    if [[ -d "${DATASETS_ROOT}/${ood}/hf_dataset" ]]; then echo "${DATASETS_ROOT}/${ood}/hf_dataset";
    else echo "${DATASETS_ROOT}/${ood}"; fi
}

prepare_ood_cache() {
    # Generate + judge BOTH the OOD validation and test splits. The validation
    # split calibrates the OOD transfer exactly like ID (aggregation rule for the
    # head, uncertainty->confidence normalization for baselines) so that no test
    # statistics ever leak, and OOD ECE/Acc are properly calibrated.
    local ood="$1" ood_cache; ood_cache="$(_ood_cache_dir "${ood}")"
    mkdir -p "${ood_cache}"
    local ood_splits="validation,test"
    if ! cache_splits_ready "${ood_cache}" "${ood_splits}"; then
        echo "  Generating OOD validation+test cache for ${ood}..."
        "${PYTHON_BIN:-python}" scripts/generate.py \
            --dataset "${ood}" --split "${ood_splits}" \
            --max_samples "${GEN_MAX_OOD_VAL:-${GEN_MAX_OOD:-0}},${GEN_MAX_OOD:-0}" \
            --max_new_tokens "${GEN_MAX_NEW_TOKENS:-768}" --backend "${BACKEND:-vllm}" \
            --model_path "${MODEL_PATH}" --dataset_path "$(_ood_dataset_path "${ood}")" \
            --cache_dir "${ood_cache}" --batch_size "${GEN_BATCH_SIZE:-32}" \
            --free_form_batch_size "${FREE_FORM_GEN_BATCH_SIZE:-8}" --skip_existing \
            2>&1 | tee "${LOGS_ROOT}/data/generate_ood_${ood}.log"
    fi
    local ignore_force=0
    [[ -n "${FORCE_OOD_JUDGE_DATASETS:-}" ]] && ignore_force=1
    local forced=0
    for d in ${FORCE_OOD_JUDGE_DATASETS:-}; do [[ "${d}" == "${ood}" ]] && forced=1; done
    if [[ "${forced}" == "1" ]] || should_run_judge_for_splits "${ood_cache}" "${ood_splits}" "ood/${ood}" "${ignore_force}"; then
        "${PYTHON_BIN:-python}" scripts/judge.py \
            --cache_dir "${ood_cache}" --split "${ood_splits}" \
            --judge_model "${JUDGE_MODEL_PATH}" --judge_backend "${BACKEND:-vllm}" \
            --judge_max_new_tokens "${JUDGE_MAX_NEW_TOKENS:-512}" \
            2>&1 | tee "${LOGS_ROOT}/data/judge_ood_${ood}.log"
    fi
}
