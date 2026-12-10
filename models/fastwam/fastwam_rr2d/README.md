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

The default is spatial task 0, one episode, seed 42, ten diffusion steps and ten executed actions per replan. The model uses its configured action horizon. Each paired plan runs native dense inference on the same observation with the same noise seed. The runner enforces exact output actions on all baseline and trace plans and on each dense first plan. Later approximate plans record executed-prefix RMSE in denormalized simulator action units, including the postprocessed gripper. Inspect hit fractions as well as RMSE. Each plan row also records the risk, the planned reuse and the reason for a refresh (`warmup`, `event`, `age` or `drift`), which shows why a run reused little. A COMPLETE marker indicates the evaluator returned successfully, including when a simulated episode failed its task.

Collect separate dense traces to fit the FastWAM risk scales and reuse limits, then compare modes on held-out tasks. The shipped scales are estimates from LIBERO units. Calibrate before the adaptive comparison.

```bash
export RR_OUTPUT="$FW/results/cal-v1"
RR_MODES=trace RR_TASKS="0 1" RR_TRIALS=2 bash fastwam_rr2d/evaluate.sh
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
- `controller.py` binds the shared controller to the LIBERO state layout. The evaluator seeds the action noise identically for every plan, so a run of leading steps served from the bank reproduces the source chunk's partially denoised actions, and the computed final steps condition them on the current observation. With ten steps and shift 5 the sigma shares are about 2, 3, 3, 4, 5, 6, 9, 13, 20 and 36 percent. The default cross-chunk budget of 0.15 to 0.5 therefore serves between four and eight leading steps. The last two steps are always computed.
- `settings.json` configures all modes. The risk proxies use the share of latent positions that moved, relative visual change, and raw end-effector translation, axis-angle and two finger positions. Task priors can be keyed by the exact LIBERO instruction. Target proximity, contact force and executed-action changes are unavailable to this controller. Rotation uses differences in axis-angle coordinates, which can spike at representation boundaries. A larger `budget.chunk` or `max_age.chunk` trades accuracy for speed. `cross_chunk` with `"budget":{"chunk":[1,1]}` and `last_steps` 3 or 2 gives fixed schedules that cache the first seven or eight steps.
- `instruction.py` holds both instruction caches. With `RR_KV` enabled the text encoder output is reused for the whole episode, because the evaluator otherwise encodes the same instruction on every plan. This part is exact. `RR_TEXT=on|off` switches it independently of the K/V projections, and plan rows report `text_hits`.
- `run.py` and `evaluate.sh` provide the paired, trace and timing paths. Benchmark with RR_DETAIL and RR_PAIR unset. Planning wall time includes preprocessing, the chunk-level risk estimate, input checks, model inference and action postprocessing. The steady summary omits the first plan of each episode. It excludes simulator stepping. RR_DETAIL=1 adds synchronization for component timings. Trace mode computes dense sampled residual comparisons and incurs additional overhead.
- `decisions.jsonl` has run metadata, plan counts, synchronized plan latency, peak PyTorch allocation and episode outcome. Plan rows carry the change statistics and risk of that chunk. Detailed decision records include source, budgets, refresh intervals and input-check metrics. A trace pair compares sampled residuals at the indicated distance. Relative L2 uses the current residual norm in the denominator.
- `report.py` produces evaluation.csv and, for traces, redundancy.csv and redundancy.png. Compare baseline mean steady planning milliseconds divided by cached mean for matched tasks and settings. Inspect successes/episodes beside speedup. Different policies can visit different observations and produce different numbers of plans.
- `calibrate.py` sets each change scale to its 95th percentile over the calibration plans and anchors the gripper thresholds on the largest observed swing. Per axis it keeps the largest traced distance whose median sampled residual error stays within `residual_error_limit`, and it protects trailing steps whose cross-chunk error exceeds that limit. It only tightens the supplied settings. Fit on separate tasks or episodes and validate with paired action checks plus closed-loop success. Residual error alone does not establish control quality.

Upstream environment and checkpoint details are in the [FastWAM README](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4).
