# OpenWAM-α characterization and evaluation

Run these commands from the prepared OpenWAM checkout with its policy and simulator environments installed.

```bash
export WAM_DATA=/root/autodl-tmp/openwam
export CKPT="$WAM_DATA/checkpoints/OpenWAM-Alpha-Sim-LIBERO"
export SERVER_PYTHON=/root/openwam-policy-env/bin/python
export OPENWAM_COMPILE_BLOCKS=0
out="$WAM_DATA/rr2d-pilot"
mkdir -p "$out"
"$SERVER_PYTHON" -m unittest -v rr2d.test_cache
"$SERVER_PYTHON" -m rr2d.paired --ckpt "$CKPT" --capture "$WAM_DATA/rr-h16" \
  --config rr2d/settings.json --mode baseline --out "$out/parity"
RR_MODE=trace TASK_ID=0 EPISODES=2 bash rr2d/evaluate.sh 16 "$out/trace"
"$SERVER_PYTHON" -c 'import matplotlib' || "$SERVER_PYTHON" -m pip install matplotlib
"$SERVER_PYTHON" -m rr2d.report "$out/cal" "$out/trace"
export RR_CONFIG="$out/cal/calibration_stats.json"
"$SERVER_PYTHON" -m rr2d.paired --ckpt "$CKPT" --capture "$WAM_DATA/rr-h16" \
  --config "$RR_CONFIG" --mode adaptive_2d --out "$out/paired"
```

The paired test uses the held-out episode 1 of your existing capture. Inspect paired.jsonl and hit counts in decisions.jsonl. Verify that the baseline parity run exits successfully. Gaps of eight chunks require an episode reaching nine plans. Include a longer task for calibration, e.g. repeat trace on libero_10 and give both trace directories to report. Use distinct output directories. report writes calibration_stats.json and calibration_fit.csv, which lists the median residual error per axis and distance.

## Closed-loop comparison

```bash
for mode in baseline cross_step cross_chunk fixed_2d adaptive_2d; do
  RR_MODE="$mode" EPISODES=2 TASK_ID=1 bash rr2d/evaluate.sh 16 "$out/$mode" || break
done
"$SERVER_PYTHON" -m rr2d.report "$out/comparison" \
  "$out"/{baseline,cross_step,cross_chunk,fixed_2d,adaptive_2d}
RR_MODE=adaptive_2d RR_DETAIL=1 TASK_ID=1 bash rr2d/evaluate.sh 16 "$out/adaptive-detail"
"$SERVER_PYTHON" -m rr2d.report "$out/detail" "$out/adaptive-detail"
```

evaluation.csv contains client time including network and buffered requests, steady planning mean and P95, success counts, allocator peak, decision fractions, mean risk and the fraction of plans refreshed by an event, age or drift. Detailed runs also produce per-mode stack timings, risk/interval trajectories and the heatmap from the same logs. RR_DETAIL=0 collects chunk timing and counts. Detailed CUDA-event timing includes controller synchronization and adds instrumentation overhead. The transformer/compute-or-add interval times stack plus residual storage on misses, residual addition on hits. Client and plan latencies have different denominators. For full evaluation after verifying speedup and outcome quality, repeat evaluate.sh for SUITE in libero_spatial/libero_object/libero_goal/libero_10, TASK_ID from 0 through 9 and EPISODES=50 with a fresh directory per task and mode. Evaluate sequentially on one GPU.

## Implementation and assumptions

serve.py attaches instance-local observers and a replacement run_joint_loop to the existing loaded dual joint-self-attention model. Engine.generate is one plan, architecture.generate owns the synchronized two-scheduler loop, architecture.forward receives the clean first-frame latent and embeds current noisy video/action inputs. The driver owns the full joint stack; its two residual streams are captured and restored atomically. Both current output heads, scheduler updates, clean anchor restoration and inactive-action noise handling execute normally. Baseline installs only the plan timer. The baseline deploy launcher remains available. evaluate.sh disables velocity reuse and compiled stack paths and keeps the prompt embedding cache enabled. This targets the original joint driver with no persistent transformer-generated KV writes. The instruction K/V integration is available through RR_KV and ablate_kv.sh. The preparation script applies the native hooks.

controller.py retains one original-dtype residual pair per schedule index plus a reference to the latest full result. OpenWAM seeds the video and action noise identically for every plan, so the stack input at a given step changes between chunks mainly through the clean first-frame tokens. At the start of a chunk the controller compares the first-frame latent and the raw state (translation, rotation-6D, gripper) with the previous chunk and with the chunk that filled the bank. One device-to-host transfer yields the risk, the budgets and the refresh decision. The first joint-stack call expands them into a plan over the schedule, weighting each step by the sigma decrements of both streams. Reused steps cost one further transfer for the input check. Fixed modes use a constant risk and refresh only by age. Adaptive mode uses task prior keyed by exact prompt, decaying gripper activity, the share of first-frame latent positions that moved and normalized inter-plan visual/proprioceptive changes. Past executed OSC actions, contact and target proximity are unavailable at this server boundary. Rapid gripper motion acts as a transition proxy.

report.py calibrates on the first trace episode. It sets each change scale to its 95th percentile, anchors the gripper thresholds on the largest swing, keeps per axis the largest traced distance whose median sampled residual error stays within `residual_error_limit`, and protects trailing steps that exceed it. `calibration_stream` selects the action residual (default) or the larger of both streams as that error. Calibration only tightens settings.json. Trace sampling and serial correlation limit calibration certainty. Trace history retains at most nine chunks of sampled residuals; performance mode retains only actual refresh entries. The paired runner tests actual cache decisions with matched seeds and inputs, reporting per-step velocity errors and native final action/prefix RMSE. RMSE aggregates native EEF10 coordinates. Inspect held-out hit counts when interpreting zero error.

sweep.py writes and runs matched policies. `init` produces the dense baseline, fixed cross-chunk schedules that cache the first seven or eight of ten steps with a refresh every four or eight chunks, each axis alone, `fixed_2d` and `adaptive_2d`. `--budgets` adds adaptive policies with other low-risk chunk budgets.

```bash
"$SERVER_PYTHON" -m rr2d.sweep init --base "$RR_CONFIG" --spec "$out/policies.json" --budgets 0.35 0.65
"$SERVER_PYTHON" -m rr2d.sweep run --spec "$out/policies.json" --out "$out/sweep" --suites libero_spatial --tasks 0 1 --episodes 10
```

settings.json is the shared parameter file and the project README describes its keys. RR_MODE selects the five comparison modes or dense trace. Planning is in Controller.begin and Controller.choose; a future block-group implementation would need different stack boundaries. Reset on episode, prompt, schedule and layout changes discards stale entries. Each new server/model has its own controller. The project does not require weight edits.
