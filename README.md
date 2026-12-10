# RolloutReuse

COMS6998 Project · wz2807

RolloutReuse accelerates world action model inference by reusing transformer residuals across denoising steps and action chunks. A task-aware controller decides once per chunk how much to reuse. The instruction cache can be enabled independently. The two LIBERO integrations share the cache implementations and retain their native schedulers, action heads and evaluation scripts.

| Component | Location | Responsibility |
|---|---|---|
| Reusable PyTorch core | [rollout_reuse](rollout_reuse/) | Risk estimation, per-chunk reuse planning, residual storage, calibration, instruction K/V projection and invalidation |
| OpenWAM-α | [model adapter](models/openwam-alpha/rr2d/) | Reuse paired video/action stack residuals. Apply instruction K/V to both streams. |
| FastWAM | [model adapter](models/fastwam/fastwam_rr2d/) | Reuse action stack residuals. Preserve native video prefill. Encode the instruction once per episode and cache its K/V in visited action and video layers. |
| Experiments | [LIBERO runbook](docs/libero.md) | Matched correctness checks and four-arm benchmarks on one GPU |

## How reuse is decided

Both models denoise every chunk from the same seeded noise, so the stack input at a given step is nearly the same from one chunk to the next. The controller uses this in three stages.

1. **Chunk level.** At the start of a chunk it measures how far the observation latent and the proprioceptive state moved since the previous chunk and since the cached residuals were computed. This gives a risk score from the manipulation phase (task prior and recent gripper activity), the share of the scene that is moving, and the rate of change. A gripper transition, a large jump, accumulated drift or an expired refresh interval discards the cached residuals.
2. **Plan.** Each denoising step integrates a share of the noise-to-data path given by its sigma decrement. Skipping a step spends that share of a budget. Steps are served from the previous chunks' residuals in order of increasing share until the cross-chunk budget is spent, so the cheap early steps of a shifted schedule are reused first and the final steps are always computed. Steps that remain computed can reuse the residual of the latest computed step within a second, smaller budget. Higher risk shrinks both budgets and both refresh intervals.
3. **Step level.** A reused step adds the stored residual to the current input. One cosine and deviation check on a sparse sample of the current stack input rejects a source whose input no longer matches, and that step is computed.

| Setting | Meaning |
|---|---|
| `budget` | Per axis, the sigma share that may be reused in one chunk at maximum and at zero risk |
| `max_age` | Per axis, the exclusive reuse distance at zero risk: chunks since the last refresh, or steps since the last computed step |
| `gate` | Per axis, the minimum cosine and maximum deviation of the stack input against its source. `null` disables the check |
| `first_steps`, `last_steps` | Steps at either end that are always computed |
| `scale`, `gripper_event`, `event_limit`, `drift_limit` | Normalizers for the change signals and the thresholds that force a refresh |
| `risk_weights`, `task_priors`, `default_prior`, `phase_decay` | Risk from phase, moving scene share and rate of change. Priors are keyed by the exact instruction |
| `fixed_risk` | Risk used by the non-adaptive modes |
| `residual_error_limit` | Median traced residual error above which calibration shortens an age limit or protects a tail step |

`cross_chunk` with a budget of one is a fixed-interval cross-chunk cache. `cross_step` uses the step axis alone. `fixed_2d` combines both at a fixed risk and reacts to nothing. `adaptive_2d` adds the risk score and the forced refreshes.

## Prepare a model

From this repository, run either command. Each creates a **new checkout** at a pinned upstream revision, copies the shared core and model adapter into it, and applies any required native hooks. The prepared checkouts are self-contained source trees. Model weights and Python environments are managed separately.

```bash
python3 scripts/prepare.py openwam-alpha checkouts/openwam-alpha
python3 scripts/prepare.py fastwam checkouts/fastwam-policy
```

On AutoDL, use destinations on the data disk. To reuse a local Git clone, append `--source /path/to/upstream`. Local mode reads committed upstream objects at the pinned revision. After editing the core or adapters, prepare a new directory to test that version.

| Model | Upstream revision | Model-specific instructions |
|---|---|---|
| [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) | `74457862cd39f4f0147e99eced627931a5617ed1` | [Characterization, calibration and evaluation](models/openwam-alpha/rr2d/README.md) |
| [FastWAM](https://github.com/yuantianyuan01/FastWAM) | `7faa71108368fbb3b6885649f112af607427a2d4` | [Environment setup, weights and evaluation](models/fastwam/fastwam_rr2d/README.md) |

## Run the tests

Use the appropriate model environment with PyTorch and pytest available. Run each command from its prepared checkout.

```bash
# OpenWAM-α
PYTHONPATH="$PWD" python -m pytest -q rr2d/test_*.py

# FastWAM
PYTHONPATH="$PWD/src:$PWD" python -m pytest -q fastwam_rr2d/test_*.py
```

## Plug the controller into another model

Install the core with `python -m pip install -e .` from this repository in a PyTorch environment. For the included adapters, the preparation script already copies the core into the runtime import path.

1. Create a `rollout_reuse.Controller(settings, mode, rotation_dim=..., gripper_dim=...)` for each independent episode. The provided risk estimator expects an XYZ translation followed by rotation and gripper values. Use the adapter settings JSON as a starting point.
2. At the start of each chunk call `begin(signature, observation_latents, proprio, instruction, weights=sigma_decrements)`. Include the instruction, schedule and relevant tensor layouts in the signature. Call `clear()` on episode reset. Keep the initial noise identical across chunks, for example with a fixed seed. Cross-chunk reuse relies on it, and the input check falls back to dense steps without it.
3. At the input to the chosen transformer stack, build `rollout_reuse.fingerprint(streams, sample_tokens)` and call `choose(step_index, normalized_timesteps, fingerprint, step_count)`. On a miss, run the native stack and call `store(..., inputs, outputs)` with corresponding tuples of hidden states. On a hit, add each stored residual to the corresponding **current** input. Continue through the native output heads and scheduler.
4. For instruction K/V reuse, identify the static instruction prefix and dynamic conditioning suffix of each layer's context. Refresh the suffix on the first visit each plan and preserve the current attention mask. The [FastWAM adapter](models/fastwam/fastwam_rr2d/instruction.py) shows the lifecycle. This assumes evaluation mode, fixed weights and tokenwise K/V projection.

Use model-specific calibration and paired action checks before interpreting a speedup. The [four-arm protocol](docs/libero.md) measures residual reuse alone, K/V alone and the combination against the same model's dense baseline.
