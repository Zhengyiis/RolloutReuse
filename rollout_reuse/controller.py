"""Whole-stack cache for one or more hidden-state streams."""

import math
from dataclasses import dataclass
import torch


def sample(x, n):
    return x[:, :: max(1, math.ceil(x.shape[1] / n))][:, :n].detach().float().flatten()


def relative(x, y):
    return (x - y).norm() / y.norm().clamp_min(1e-8)


def similarity(x, y):
    nx, ny = x.norm(), y.norm()
    cosine = torch.where((nx + ny) == 0, 1.0, x.dot(y) / (nx * ny).clamp_min(1e-12))
    return cosine.clamp(-1, 1), (x - y).abs().amax() / y.abs().mean().clamp_min(1e-8)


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
        self.cfg, self.mode = cfg, mode
        self.clear()

    def clear(self):
        self.c = -1
        self.bank = {}
        self.latest = None
        self.prev = None
        self.signature = None
        self.history = {}

    def begin(self, signature, obs, prop, prompt):
        if self.signature != signature:
            self.clear()
        self.signature = signature
        self.c += 1
        self.latest = None
        z = obs.detach().float().flatten(2)
        scene = z.var(dim=-1, unbiased=False).mean()
        visual = z.flatten()
        p = prop.flatten().float()
        if p.numel() != self.proprio_dim:
            raise ValueError(
                f"Expected {self.proprio_dim} proprioceptive values, got {p.numel()}"
            )
        scale = self.cfg["scale"]
        prior = self.cfg["task_priors"].get(prompt, self.cfg["default_prior"])
        prev_z, prev_p = self.prev or (visual, p)
        changes = [relative(visual, prev_z)]
        for sl in (
            slice(0, 3),
            slice(3, self.rotation_end),
            slice(self.rotation_end, None),
        ):
            changes.append((p[sl] - prev_p[sl]).square().mean().sqrt())
        scene, *changes = torch.stack([scene, *changes]).tolist()
        physical = max(
            v / max(scale[key], 1e-8)
            for v, key in zip(changes, ["obs", "translation", "rotation", "gripper"])
        )
        event = (
            changes[-1] >= self.cfg["gripper_event"]
            or physical >= self.cfg["event_limit"]
        )
        self.force = self.c == 0 or event
        if event:
            self.bank.clear()
        D = max(prior, min(1.0, changes[-1] / self.cfg["gripper_event"]))
        C = min(1.0, scene / max(scale["scene"], 1e-8))
        V = min(1.0, physical)
        w = self.cfg["risk_weights"]
        self.risk = sum(a * b for a, b in zip(w, (D, C, V))) / sum(w)
        self.meta = dict(
            D=D,
            C=C,
            V=V,
            risk=self.risk,
            scene=scene,
            obs_change=changes[0],
            translation=changes[1],
            rotation=changes[2],
            gripper=changes[3],
        )
        self.prev = visual, p
        self.condition = (
            visual,
            p[:3],
            p[3 : self.rotation_end],
            p[self.rotation_end :],
        )
        self.tau = {
            axis: max(1, math.floor(limit - (limit - 1) * self.risk))
            if self.mode == "adaptive_2d"
            else limit
            for axis, limit in self.cfg["max_age"].items()
        }

    def choose(self, k, sigma, fp, steps):
        log = dict(tau_step=self.tau["step"], tau_chunk=self.tau["chunk"])
        protected = k < self.cfg["first_steps"] or k >= steps - self.cfg["last_steps"]
        if self.force or protected:
            return (
                None,
                "full",
                dict(log, reason="chunk_refresh" if self.force else "protected"),
            )
        candidates = []
        for axis, e in [("step", self.latest), ("chunk", self.bank.get(k))]:
            if (
                self.mode.startswith("cross_")
                and self.mode != "cross_" + axis
                or e is None
            ):
                continue
            age = k - e.k if axis == "step" else self.c - e.c
            if (
                not 0 < age < self.tau[axis]
                or max(abs(x - y) for x, y in zip(sigma, e.sigma))
                > self.cfg["max_sigma_gap"]
            ):
                continue
            lo, hi, dmin, dmax = self.cfg["thresholds"][axis]
            risk = self.risk if self.mode == "adaptive_2d" else 0.0
            ct, dt = lo + (hi - lo) * risk, dmax - (dmax - dmin) * risk
            pairs = [similarity(x, y) for x, y in zip(fp, e.fp)]
            co, de = torch.stack(
                [
                    torch.stack([v[i] for v in pairs]).amin()
                    if i == 0
                    else torch.stack([v[i] for v in pairs]).amax()
                    for i in range(2)
                ]
            ).tolist()
            log.update({axis + "_cos": co, axis + "_dev": de})
            if co >= ct and de <= dt:
                score = sum(
                    x * w
                    for x, w in zip(
                        (
                            (1 - co) / max(1 - ct, 1e-8),
                            de / max(dt, 1e-8),
                            age / self.tau[axis],
                        ),
                        self.cfg["rank_weights"],
                    )
                )
                candidates.append((score, axis, e, age))
        if not candidates:
            return None, "full", dict(log, reason="no_valid_candidate")
        _, axis, e, age = min(candidates, key=lambda item: item[0])
        return e, axis, dict(log, reason="validated", age=age)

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
