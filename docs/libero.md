# Instruction K/V with RolloutReuse-2D

Start from a copy of the RolloutReuse project on the server. Run each model in its own inference environment. For long runs, create a screen session with `screen -S rr2d`. Detach with Ctrl+A then D and reattach with `screen -r rr2d`.

## OpenWAM-α

From the RolloutReuse project root, create a checkout on the data disk. This uses the upstream clone and policy and simulator environments from the previous OpenWAM smoke run.

```bash
python3 scripts/prepare.py openwam-alpha /root/autodl-tmp/openwam-rr2d --source /root/OpenWAM
cd /root/autodl-tmp/openwam-rr2d
export WAM_DATA=/root/autodl-tmp/openwam
export CKPT="$WAM_DATA/checkpoints/OpenWAM-Alpha-Sim-LIBERO"
export SERVER_PYTHON=/root/openwam-policy-env/bin/python
export OPENWAM_COMPILE_BLOCKS=0 PYTHONPATH="$PWD:${PYTHONPATH:-}"
export RR_OUTPUT="$WAM_DATA/rr2d-kv-pilot-v1"
mkdir -p "$RR_OUTPUT"
```

Run K/V alone against the dense reference on the same saved observations. The following full-shape diagnostic preserves the matrix multiplication shape. A successful exit requires identical actions and velocity outputs. The second command exercises the actual split refresh with RR2D and records action and velocity deviations against dense inference. Choose RR_CONFIG explicitly to use calibrated OpenWAM settings. Settings files fitted for the earlier threshold-based controller are rejected; calibrate again from rr2d/settings.json.

```bash
export RR_CONFIG="${RR_CONFIG:-$PWD/rr2d/settings.json}"
RR_KV=lifetime RR_KV_REFRESH=full "$SERVER_PYTHON" -m rr2d.paired \
  --ckpt "$CKPT" --capture "$WAM_DATA/rr-h16" --config "$RR_CONFIG" \
  --mode baseline --out "$RR_OUTPUT/parity-full"
RR_KV=lifetime RR_KV_REFRESH=split "$SERVER_PYTHON" -m rr2d.paired \
  --ckpt "$CKPT" --capture "$WAM_DATA/rr-h16" --config "$RR_CONFIG" \
  --mode adaptive_2d --out "$RR_OUTPUT/paired-combined"
RR_DETAIL=0 RR_KV_REFRESH=split SUITE=libero_spatial TASK_ID=0 EPISODES=1 \
  bash rr2d/ablate_kv.sh
cat "$RR_OUTPUT/report/evaluation.csv"
```

For a matched-input K/V-only split check, repeat the first command with RR_KV_REFRESH=split and a new output directory. The default action tolerance is zero. RR_PAIR_ATOL supplies an explicit absolute tolerance for warmed split projections; record any selected tolerance. Split projections can select a different GEMM kernel. Inspect max_action_error, prefix_rmse and velocity_rmse.

## FastWAM

From the RolloutReuse project root, prepare the model and activate the existing FastWAM environment. For a new environment, follow the [FastWAM setup](../models/fastwam/fastwam_rr2d/README.md). The overlay supports the original eager, unconditioned two-camera action policy at upstream commit `7faa71108368fbb3b6885649f112af607427a2d4`.

```bash
export FW=/root/autodl-tmp/fastwam-2d
python3 scripts/prepare.py fastwam "$FW/fastwam-policy"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$FW/env"
cd "$FW/fastwam-policy"
export FASTWAM_RELEASE="$FW/checkpoints/fastwam_release"
export DIFFSYNTH_MODEL_BASE_PATH="$FW/checkpoints" LIBERO_CONFIG_PATH="$FW/libero-config"
export HF_HOME="$FW/hf" MODELSCOPE_CACHE="$FW/modelscope" CUDA_VISIBLE_DEVICES=0

RR_OUTPUT="$FW/results/rr2d-kv-parity-v1" RR_PAIR=1 RR_MODES=baseline \
  RR_KV=lifetime RR_KV_REFRESH=full bash fastwam_rr2d/evaluate.sh
RR_OUTPUT="$FW/results/rr2d-kv-paired-v1" RR_PAIR=1 RR_MODES=adaptive_2d \
  RR_KV=lifetime RR_KV_REFRESH=split bash fastwam_rr2d/evaluate.sh

export RR_OUTPUT="$FW/results/rr2d-kv-pilot-v1"
RR_PAIR=0 RR_DETAIL=0 RR_KV_REFRESH=split RR_TASKS=0 RR_TRIALS=1 \
  bash fastwam_rr2d/ablate_kv.sh
cat "$RR_OUTPUT/report/evaluation.csv"
```

In paired mode the reference bypasses both caches and uses the same observation and noise seed. K/V-only checks enforce the absolute action tolerance on every plan, and combined checks enforce it on the first dense plan and log the error thereafter. Default tolerance is zero. RR_SETTINGS selects a calibrated FastWAM settings file. For multiple tasks set RR_SUITES, RR_TASKS and RR_TRIALS as in fastwam_rr2d/README.md.

## Read the four-arm comparison

| RR2D mode | RR_KV | Computation |
|---|---|---|
| baseline | off | Dense reference |
| baseline | lifetime | Instruction cache only |
| adaptive_2d | off | RR2D only |
| adaptive_2d | lifetime | Combined |

Each visited cross-attention module caches its projected, normalized text keys and projected values. Queries, masks and attention are current. With lifetime/split, its first visit in a new compatible plan refreshes the proprioceptive suffix. A repeated visit in that plan reuses the assembled pair. Prompt or layout changes invalidate entries and episode boundaries clear them. FastWAM's native video prefill still runs. With RR_KV enabled the FastWAM arms also reuse the text encoder output within an episode; set RR_TEXT=off to measure the K/V projections alone, or RR_TEXT=on with RR_KV=off to measure the embedding alone. OpenWAM's existing prompt embedding cache stays on across all four arms. RR_KV=plan is an optional within-plan control. Both K/V and residual entries consume device memory.

Read plan_hits (within-plan reuses), static_hits (cross-plan instruction reuses), text_hits (FastWAM plans that skipped the text encoder), projected_tokens and cache_bytes in decisions.jsonl alongside RR2D's step and chunk counts, risk and refresh reasons. Off arms do not instrument native token projections. A skipped transformer stack executes no internal K/V lookup, so both caches can work even when their standalone savings overlap. Compare each model's warm planning latency and LIBERO success across identical tasks, seeds, horizons and RR2D settings. To measure K/V's marginal benefit on top of RR2D, divide RR2D-only latency by combined latency. Use a fresh RR_OUTPUT for any settings or task changes. The single-episode pilot checks operation; it cannot establish a success-rate difference.
