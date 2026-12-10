#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FASTWAM_RELEASE:?Set FASTWAM_RELEASE to the directory with checkpoint and stats}"
: "${RR_OUTPUT:?Set RR_OUTPUT to a new experiment output root}"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$PWD/checkpoints}"
for mode in ${RR_MODES:-baseline}; do
    for suite in ${RR_SUITES:-libero_spatial}; do
        for task in ${RR_TASKS:-0}; do
            variant=""
            if [[ ${RR_KV:-off} != off ]]; then variant="/kv-${RR_KV}-${RR_KV_REFRESH:-split}"; fi
            if [[ -n ${RR_TEXT:-} ]]; then variant="$variant/text-$RR_TEXT"; fi
            out="$RR_OUTPUT/$mode$variant/$suite/task$task"
            if [[ -f "$out/COMPLETE" ]]; then continue; fi
            mkdir -p "$out"
            RR_MODE="$mode" python -m fastwam_rr2d.run \
                task=libero_uncond_2cam224_1e-4 "ckpt=$FASTWAM_RELEASE/libero_uncond_2cam224.pt" \
                "EVALUATION.dataset_stats_path=$FASTWAM_RELEASE/libero_uncond_2cam224_dataset_stats.json" \
                "EVALUATION.output_dir=$out" "EVALUATION.task_suite_name=$suite" "EVALUATION.task_id=$task" \
                "EVALUATION.num_trials=${RR_TRIALS:-1}" EVALUATION.sigma_shift=5.0 "seed=${RR_SEED:-42}" \
                "EVALUATION.num_inference_steps=${RR_STEPS:-10}" "EVALUATION.replan_steps=${RR_REPLAN:-10}" \
                EVALUATION.compile_action_infer=false EVALUATION.visualize_future_video=false
            touch "$out/COMPLETE"
        done
    done
done
