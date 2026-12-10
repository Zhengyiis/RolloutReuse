# RolloutReuse

COMS6998 Project · wz2807

RolloutReuse accelerates world action model inference by reusing transformer residuals across denoising steps and action chunks. The instruction K/V cache can be enabled independently. The two LIBERO integrations share the cache implementations and retain their native schedulers, action heads and evaluation scripts.

| Component | Location | Responsibility |
|---|---|---|
| Reusable PyTorch core | [rollout_reuse](rollout_reuse/) | Candidate selection, risk estimation, residual storage, instruction K/V projection and invalidation |
| OpenWAM-α | [model adapter](models/openwam-alpha/rr2d/) | Reuse paired video/action stack residuals. Apply instruction K/V to both streams. |
| FastWAM | [model adapter](models/fastwam/fastwam_rr2d/) | Reuse action stack residuals. Preserve native video prefill. Cache instruction K/V in visited action and video layers. |
| Experiments | [LIBERO runbook](docs/libero.md) | Matched correctness checks and four-arm benchmarks on one GPU |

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
2. At the start of each chunk call `begin(signature, observation_latents, proprio, instruction)`. Include the instruction, schedule and relevant tensor layouts in the signature. Call `clear()` on episode reset.
3. At the input to the chosen transformer stack, build the current fingerprint and call `choose(step_index, normalized_timesteps, fingerprint, step_count)`. On a miss, run the native stack and call `store(..., inputs, outputs)` with corresponding tuples of hidden states. On a hit, add each stored residual to the corresponding **current** input. Continue through the native output heads and scheduler.
4. For instruction K/V reuse, identify the static instruction prefix and dynamic conditioning suffix of each layer's context. Refresh the suffix on the first visit each plan and preserve the current attention mask. The [FastWAM adapter](models/fastwam/fastwam_rr2d/instruction.py) shows the lifecycle. This assumes evaluation mode, fixed weights and tokenwise K/V projection.

Use model-specific calibration and paired action checks before interpreting a speedup. The [four-arm protocol](docs/libero.md) measures residual reuse alone, K/V alone and the combination against the same model's dense baseline.
