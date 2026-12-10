# RolloutReuse-2D for FastWAM on LIBERO

This overlay targets upstream FastWAM commit `7faa71108368fbb3b6885649f112af607427a2d4` and the original unconditioned two-camera checkpoint. It runs the single-process LIBERO evaluator and installs hooks for one episode at a time. It can be used in a clean upstream checkout.

## Install on AutoDL

Start inside the prepared FastWAM checkout. These commands use a separate environment on the data disk.

```bash
export FW=/root/autodl-tmp/fastwam-2d
mkdir -p "$FW"
conda create -y -p "$FW/env" python=3.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$FW/env"
export PIP_CACHE_DIR="$FW/pip-cache" HF_HOME="$FW/hf" MODELSCOPE_CACHE="$FW/modelscope"
export DIFFSYNTH_MODEL_BASE_PATH="$FW/checkpoints"
export FASTWAM_RELEASE="$FW/checkpoints/fastwam_release"
mkdir -p "$FASTWAM_RELEASE"
df -h "$FW"
python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
export LIBERO_REPO=/root/autodl-tmp/openwam/LIBERO
test -d "$LIBERO_REPO/libero/libero" || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_REPO"
python -m pip install robosuite==1.4.0 bddl==1.0.1 mujoco==3.3.2 easydict gym==0.25.2 cloudpickle opencv-python matplotlib h5py robomimic==0.2.0 future
python -m pip install --no-deps -e "$LIBERO_REPO"
python -m pip check

export LIBERO_CONFIG_PATH="$FW/libero-config"
mkdir -p "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $LIBERO_REPO/libero/libero
bddl_files: $LIBERO_REPO/libero/libero/bddl_files
init_states: $LIBERO_REPO/libero/libero/init_files
assets: $LIBERO_REPO/libero/libero/assets
datasets: $LIBERO_REPO/datasets
EOF
huggingface-cli download yuanty/fastwam libero_uncond_2cam224.pt libero_uncond_2cam224_dataset_stats.json --local-dir "$FASTWAM_RELEASE"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=0
python -c 'import torch, mujoco; from libero.libero.envs import OffScreenRenderEnv; print(torch.cuda.get_device_name(), mujoco.__version__)'
python -m unittest fastwam_rr2d.test_adapter
```

FastWAM loads its Wan tokenizer, text encoder and VAE assets through its native model loader. Allow network access and disk space on first launch. The upstream sim config requests the released checkpoint with `skip_dit_load_from_pretrain=true` and `action_dit_pretrained_path=null`. The evaluator uses one Python environment for both simulation and policy inference. The integration tests below and the local CPU tests serve different purposes.

## Pilot, characterization and timing

From the checkout with the environment active, run a dense paired check on one task first.

```bash
export RR_OUTPUT="$FW/results/paired-v1"
RR_PAIR=1 RR_MODES="baseline trace cross_step cross_chunk fixed_2d adaptive_2d" bash fastwam_rr2d/evaluate.sh
python -m fastwam_rr2d.report "$RR_OUTPUT" --out "$RR_OUTPUT/report"
cat "$RR_OUTPUT/report/evaluation.csv"
```

The default is spatial task 0, one episode, seed 42, ten diffusion steps and ten executed actions per replan. The model uses its configured action horizon. Each paired plan runs native dense inference on the same observation with the same noise seed. The runner enforces exact output actions on all baseline and trace plans and on each protected first plan. Later approximate plans record executed-prefix RMSE in denormalized simulator action units, including the postprocessed gripper. Inspect hit fractions as well as RMSE. Zero hits indicate that the gates skipped no stacks. A COMPLETE marker indicates the evaluator returned successfully, including when a simulated episode failed its task.

Collect separate dense traces to fit FastWAM scales and gates, then compare modes on held-out tasks. These initial thresholds and task priors are experimental.

```bash
export RR_OUTPUT="$FW/results/cal-v1"
RR_DETAIL=1 RR_MODES=trace RR_TASKS="0 1" RR_TRIALS=2 bash fastwam_rr2d/evaluate.sh
python -m fastwam_rr2d.report "$RR_OUTPUT" --out "$RR_OUTPUT/report"
python -m fastwam_rr2d.calibrate "$RR_OUTPUT" "$FW/settings-cal-v1.json"
export RR_SETTINGS="$FW/settings-cal-v1.json"

export RR_OUTPUT="$FW/results/heldout-v1"
RR_MODES="baseline cross_step cross_chunk fixed_2d adaptive_2d" RR_TASKS="2 3" RR_TRIALS=2 bash fastwam_rr2d/evaluate.sh
python -m fastwam_rr2d.report "$RR_OUTPUT" --out "$RR_OUTPUT/report"
```

For the 40-task comparison, select the desired number of trials per task. Fifty trials across five modes yields 10,000 episodes on one GPU. This shell loop reloads the model per task/mode. Use the paired and held-out pilots to estimate runtime, peak allocation and video disk usage first.

```bash
export RR_OUTPUT="$FW/results/suite-v1"
RR_SUITES="libero_spatial libero_object libero_goal libero_10" RR_TASKS="$(seq 0 9)" \
RR_TRIALS=50 RR_MODES="baseline cross_step cross_chunk fixed_2d adaptive_2d" bash fastwam_rr2d/evaluate.sh
python -m fastwam_rr2d.report "$RR_OUTPUT" --out "$RR_OUTPUT/report"
```

Detach with Ctrl+A then D. Reconnect with `screen -r fastwam`. Reusing the same output root skips tasks marked COMPLETE. For an interrupted task, move its task directory outside the results root, then repeat the same command. Use a fresh output root for each settings file, seed, trial count or logging change. Report calibration-task results separately when assessing generalization.

## Implementation and interpretation

- `adapter.py` wraps the action-only tensor path in `FastWAM._denoise_action_with_video_cache`. It caches the output minus the prepared action tokens across the entire MoT action stack. A hit uses current tokens plus that residual. The action input projection, action head, scheduler update and observation/video prefill execute normally. Native within-plan video K/V is part of the baseline. Baseline mode calls the native predictor directly.
- `controller.py` stores only computed entries in native dtype. Step candidates come from the latest dense step in this chunk. Chunk candidates come from a dense call at the same step in a prior chunk. It protects the first chunk, first and last denoising steps as configured, and chunks with large observed changes. Maximum ages are exclusive refresh intervals. Adaptive mode tightens the intervals and validation gates with increasing risk.
- `settings.json` configures all modes. The risk proxies use visual latent variance, relative visual change, and raw end-effector translation, axis-angle and two finger positions. Task priors can be keyed by the exact LIBERO instruction. Their default is neutral. Target proximity, contact force and executed-action changes are unavailable to this controller. Rotation uses differences in axis-angle coordinates, which can spike at representation boundaries.
- `run.py` and `evaluate.sh` provide the paired, trace and timing paths. Benchmark with RR_DETAIL and RR_PAIR unset. Planning wall time includes preprocessing, validation, CPU/GPU decision synchronization, model inference and action postprocessing. The steady summary omits the first plan of each episode. It excludes simulator stepping. RR_DETAIL=1 adds synchronization for component timings. Trace mode computes dense sampled residual comparisons and incurs additional overhead.
- `decisions.jsonl` has run metadata, plan counts, synchronized plan latency, peak PyTorch allocation and episode outcome. Detailed decision records include source, risk, refresh intervals and gate metrics for evaluated candidates. A trace pair compares sampled residuals at the indicated distance. Relative L2 uses the current residual norm in the denominator.
- `report.py` produces evaluation.csv and, for traces, redundancy.csv and redundancy.png. Compare baseline mean steady planning milliseconds divided by cached mean for matched tasks and settings. Inspect successes/episodes beside speedup. Different policies can visit different observations and produce different numbers of plans.
- `calibrate.py` estimates physical scales from dense calibration plans and searches loose cosine/deviation thresholds separately on each reuse axis. It requires at least ten accepted pairs with a 95th-percentile sampled residual error within the configured budget. It disables an axis when no gate qualifies. Fit on separate tasks or episodes and validate with paired action checks plus closed-loop success. This is an initial heuristic, and residual error alone does not establish control quality.

Upstream environment and checkpoint details are in the [FastWAM README](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4).
