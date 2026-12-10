"""Plan-based two-axis residual reuse for one or more hidden-state streams.

Once per chunk, ``begin`` turns the change in observation and proprioception into a
risk score and decides whether the cross-chunk bank is still usable. The first
``choose`` of the chunk expands that into a per-step plan: every denoising step is
served from the bank (chunk axis), from the latest computed step (step axis) or by
the native stack. Later ``choose`` calls only look the plan up and run one cheap
safety check on the stack input.

Reuse is budgeted in sigma mass. A step that integrates the fraction ``w_k`` of the
noise-to-data path spends ``w_k`` of its axis budget when it is skipped, so the
cheap early steps of a shifted schedule are reused first and the tail that carries
most of the path is always computed. Risk shrinks both budgets and both ages.
"""

import math
from dataclasses import dataclass

import torch

MODES = {
    "cross_step": ("step",),
    "cross_chunk": ("chunk",),
    "fixed_2d": ("step", "chunk"),
    "adaptive_2d": ("step", "chunk"),
}
CHANGES = ("obs", "translation", "rotation", "gripper")
EPS = 1e-9


def sample(x, n):
    return x[:, :: max(1, math.ceil(x.shape[1] / n))][:, :n].detach().float().flatten()


def relative(x, y):
    return (x - y).norm() / y.norm().clamp_min(1e-8)


def similarity(x, y):
    nx, ny = x.norm(), y.norm()
    cosine = torch.where((nx + ny) == 0, 1.0, x.dot(y) / (nx * ny).clamp_min(1e-12))
    return cosine.clamp(-1, 1), (x - y).abs().amax() / y.abs().mean().clamp_min(1e-8)


def fingerprint(streams, n):
    """Sparse token sample and sequence mean of each stack input stream."""
    streams = tuple(streams)
    return (
        tuple(sample(x, n) for x in streams),
        tuple(x.detach().float().mean(dim=1).flatten() for x in streams),
    )


def compare(fp, old):
    """Minimum cosine over all entries, maximum deviation over the token samples."""
    tokens = [similarity(x, y) for x, y in zip(fp[0], old[0])]
    cosines = [c for c, _ in tokens] + [similarity(x, y)[0] for x, y in zip(fp[1], old[1])]
    return torch.stack(cosines).amin(), torch.stack([d for _, d in tokens]).amax()


@dataclass
class Entry:
    c: int
    k: int
    sigma: tuple
    fp: tuple
    residual: tuple


class Controller:
    def __init__(self, cfg, mode, *, rotation_dim, gripper_dim):
        self.rotation_end = 3 + rotation_dim
        self.proprio_dim = self.rotation_end + gripper_dim
        if "budget" not in cfg:
            raise ValueError(
                "These settings predate the plan-based controller. "
                "Start from the adapter's settings.json and calibrate again."
            )
        self.cfg, self.mode = cfg, mode
        self.axes = MODES.get(mode, ())
        self.adaptive = mode == "adaptive_2d"
        self.clear()

    def clear(self):
        self.c = -1
        self.bank = {}
        self.latest = None
        self.prev = None
        self.anchor = None
        self.signature = None
        self.history = {}
        self.phase = 0.0
        self.plan = None

    def begin(self, signature, obs, prop, prompt, weights=None):
        """Start a chunk. ``weights`` are the per-step sigma decrements of the schedule."""
        if self.signature != signature:
            self.clear()
        self.signature = signature
        self.c += 1
        self.latest = None
        self.plan = None
        self.weights = None if weights is None else [abs(float(w)) for w in weights]
        cfg = self.cfg
        z = obs.detach().float()
        tokens = z.flatten(2) if z.dim() > 2 else z.reshape(1, 1, -1)
        p = prop.detach().flatten().float()
        if p.numel() != self.proprio_dim:
            raise ValueError(
                f"Expected {self.proprio_dim} proprioceptive values, got {p.numel()}"
            )
        groups = (
            slice(0, 3),
            slice(3, self.rotation_end),
            slice(self.rotation_end, None),
        )

        def changes(reference):
            ref_tokens, ref_p = reference
            return [relative(tokens, ref_tokens)] + [
                (p[sl] - ref_p[sl]).square().mean().sqrt() for sl in groups
            ]

        prev = self.prev or (tokens, p)
        anchor = self.anchor[1:] if self.anchor else (tokens, p)
        moved = (tokens - prev[0]).norm(dim=1)
        active = (moved > cfg["active_threshold"] * prev[0].norm(dim=1).mean()).float().mean()
        scene = tokens.var(dim=-1, unbiased=False).mean()
        # The only device-to-host transfer of the chunk-level decision.
        scene, active, *values = torch.stack(
            [scene, active, *changes(prev), *changes(anchor)]
        ).tolist()
        scale = cfg["scale"]

        def normalized(group):
            return max(v / max(scale[key], 1e-8) for v, key in zip(group, CHANGES))

        change, since_refresh = values[:4], values[4:]
        physical, drift = normalized(change), normalized(since_refresh)
        grip = change[3] / max(cfg["gripper_event"], 1e-8)
        # A gripper transition keeps the following chunks in the manipulation phase.
        self.phase = max(min(1.0, grip), self.phase * cfg["phase_decay"])
        D = max(cfg["task_priors"].get(prompt, cfg["default_prior"]), self.phase)
        C = min(1.0, active / max(scale["active"], 1e-8))
        V = min(1.0, physical)
        w = cfg["risk_weights"]
        measured = sum(a * b for a, b in zip(w, (D, C, V))) / sum(w)
        self.risk = measured if self.adaptive else cfg.get("fixed_risk", 0.0)
        self.tau = {
            axis: max(1, math.floor(limit - (limit - 1) * self.risk + 0.5))
            for axis, limit in cfg["max_age"].items()
        }
        self.budget = {
            axis: hi - (hi - lo) * self.risk for axis, (lo, hi) in cfg["budget"].items()
        }
        event = self.adaptive and (grip >= 1 or physical >= cfg["event_limit"])
        if self.anchor is None:
            refresh = "warmup"
        elif event:
            refresh = "event"
        elif self.c - self.anchor[0] >= self.tau["chunk"]:
            refresh = "age"
        elif self.adaptive and drift >= cfg["drift_limit"]:
            refresh = "drift"
        else:
            refresh = None
        if refresh:
            self.bank.clear()
            self.anchor = (self.c, tokens, p)
        self.refresh = refresh
        # Warm-up and event chunks run every step; scheduled refreshes keep step reuse.
        self.dense = refresh in ("warmup", "event")
        self.meta = dict(
            D=D,
            C=C,
            V=V,
            risk=self.risk,
            measured_risk=measured,
            scene=scene,
            active=active,
            obs_change=change[0],
            translation=change[1],
            rotation=change[2],
            gripper=change[3],
            drift=drift,
            refresh=refresh,
            bank_age=self.c - self.anchor[0],
        )
        self.prev = tokens, p

    def _plan(self, steps):
        cfg = self.cfg
        w = self.weights
        if w is None or len(w) != steps or sum(w) <= 0:
            w = [1.0] * steps
        total = sum(w)
        w = [x / total for x in w]
        plan = ["full"] * steps
        eligible = range(cfg["first_steps"], steps - cfg["last_steps"])
        if "chunk" in self.axes and not self.refresh:
            left = self.budget["chunk"]
            for k in sorted(eligible, key=lambda k: (w[k], k)):
                if w[k] > left + EPS:
                    break
                if k in self.bank:
                    plan[k] = "chunk"
                    left -= w[k]
        if "step" in self.axes and not self.dense:
            left = self.budget["step"]
            source = None
            for k in range(steps):
                if plan[k] != "full":
                    continue
                if (
                    k in eligible
                    and source is not None
                    and k - source < self.tau["step"]
                    and w[k] <= left + EPS
                ):
                    plan[k] = "step"
                    left -= w[k]
                else:
                    source = k
        self.meta.update(
            planned_step=plan.count("step"),
            planned_chunk=plan.count("chunk"),
            reused_mass=sum(x for x, axis in zip(w, plan) if axis != "full"),
        )
        return plan

    def choose(self, k, sigma, fp, steps):
        if self.plan is None or len(self.plan) != steps:
            self.plan = self._plan(steps)
        axis = self.plan[k]
        log = dict(
            tau_step=self.tau["step"],
            tau_chunk=self.tau["chunk"],
            budget_step=self.budget["step"],
            budget_chunk=self.budget["chunk"],
            planned=axis,
        )
        if axis == "full":
            return None, "full", dict(log, reason=self.refresh or "planned")
        e = self.latest if axis == "step" else self.bank.get(k)
        if e is not None:
            age = k - e.k if axis == "step" else self.c - e.c
        if (
            e is None
            or age <= 0
            or (axis == "step" and (e.c != self.c or age >= self.tau["step"]))
            or max(abs(x - y) for x, y in zip(sigma, e.sigma)) > self.cfg["max_sigma_gap"]
        ):
            return None, "full", dict(log, reason="no_valid_source")
        gate = (self.cfg.get("gate") or {}).get(axis)
        if gate is not None:
            cos, dev = torch.stack(compare(fp, e.fp)).tolist()
            log.update({axis + "_cos": cos, axis + "_dev": dev})
            if not (cos >= gate[0] and dev <= gate[1]):
                return None, "full", dict(log, reason="gate")
        if axis == "step":
            # Later chunks may serve this step from the bank as well.
            self.bank[k] = Entry(self.c, k, sigma, fp, e.residual)
        return e, axis, dict(log, reason="planned", age=age)

    def store(self, k, sigma, fp, inputs, outputs):
        e = Entry(
            self.c,
            k,
            sigma,
            fp,
            tuple((y - x).detach() for x, y in zip(inputs, outputs)),
        )
        self.latest = e
        self.bank[k] = e
        return e
