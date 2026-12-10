"""Request-scoped, inference-only conditioning projections for Wan and ActionDiT."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from threading import Lock
from time import perf_counter

import torch


@dataclass
class Config:
    enabled: bool = True
    mode: str = "lifetime"
    storage: str = "inplace"
    reset_on_episode: bool = True
    lazy_init: bool = True
    max_cache_mib: float | None = None
    profiling: bool = False
    verify: bool = False
    dynamic_projection: str = "split"

    def __post_init__(self):
        if self.mode not in ("disabled", "plan", "lifetime") or self.storage not in ("concat", "inplace"):
            raise ValueError("Unknown conditioning cache mode or storage")
        if self.dynamic_projection not in ("split", "full"):
            raise ValueError("dynamic_projection must be split or full")
        if not self.reset_on_episode or not self.lazy_init:
            raise ValueError("Only episode-scoped, lazy conditioning cache entries are supported")
        if self.max_cache_mib is not None and not (0 <= self.max_cache_mib < float("inf")):
            raise ValueError("max_cache_mib must be finite and nonnegative")


@dataclass
class Entry:
    layout: tuple
    generation: int
    pair: tuple
    static: tuple
    nbytes: int


def allocated(*tensors):
    stores = {(t.device, t.untyped_storage().data_ptr()): t.untyped_storage().nbytes() for t in tensors}
    return sum(stores.values())


class Cache:
    def __init__(self, config):
        self.config = config
        self.generation = 0
        self.clear()

    def invalidate(self):
        self.entries = {}
        self.nbytes = 0
        self.boundary = None
        self.context_layout = None

    def clear(self):
        self.invalidate()
        self.key = None

    def begin_episode(self):
        self.clear()

    def begin_plan(self, key):
        if self.key != key or self.config.mode == "plan":
            self.invalidate()
        self.key = key
        self.boundary = None
        self.generation += 1
        self.stats = Counter(
            dict.fromkeys(
                (
                    "plan_hits",
                    "plan_misses",
                    "static_hits",
                    "static_misses",
                    "kv_projection_pairs",
                    "projected_tokens",
                    "capacity_bypasses",
                ),
                0,
            )
        )
        if self.config.profiling:
            for name in ("projection_ms", "cross_attention_ms", "dit_ms", "engine_planning_ms"):
                self.stats[name] = 0.0
        self.events = []

    def bind_context(self, inputs, has_proprio):
        # The raw text context and static mask stay fixed throughout a native plan.
        # Read validity once per plan, outside the compiled layer loop.
        ctx = inputs["context"]
        length = ctx.size(1)
        boundary = (length, length + int(has_proprio))
        if self.boundary != boundary:
            validity = inputs.get("context_mask")
            if validity is None:
                validity = inputs.get("seq_lens")
            mask = (
                None
                if validity is None
                else (validity.shape, str(validity.dtype), validity.detach().contiguous().cpu().numpy().tobytes())
            )
            layout = (ctx.shape, ctx.stride(), ctx.device, ctx.dtype, boundary, mask)
            if self.context_layout != layout:
                self.invalidate()
                self.context_layout = layout
            self.boundary = boundary

    @contextmanager
    def measure(self, name, device):
        if device.type == "cuda":
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            stream = torch.cuda.current_stream(device)
            start.record(stream)
            try:
                yield
            finally:
                end.record(stream)
                self.events.append((name, start, end))
        else:
            start = perf_counter()
            try:
                yield
            finally:
                self.stats[name] += (perf_counter() - start) * 1000

    def report(self):
        if self.events:
            self.events[-1][2].synchronize()
            for name, start, end in self.events:
                self.stats[name] += start.elapsed_time(end)
            self.events.clear()
        return dict(self.stats, kv_projection_calls=2 * self.stats["kv_projection_pairs"], cache_bytes=self.nbytes)

    def get_or_compute_kv(self, module, ctx, heads=False):
        axis = 2 if heads else 1

        def project(x, *, diagnostic=False):
            def forward():
                pair = module.norm_k(module.k(x)), module.v(x)
                if heads:
                    return tuple(t.unflatten(-1, (module.num_heads, -1)).transpose(1, 2) for t in pair)
                return pair

            if diagnostic:
                return forward()
            self.stats["kv_projection_pairs"] += 1
            self.stats["projected_tokens"] += x.size(0) * x.size(1)
            if self.config.profiling:
                with self.measure("projection_ms", x.device):
                    return forward()
            return forward()

        prefix = self.boundary
        if prefix is None or not self.config.enabled or self.config.mode == "disabled":
            return project(ctx)
        static_len, total = prefix
        if ctx.size(1) != total:
            return project(ctx)
        layout = (
            ctx.shape,
            ctx.stride(),
            ctx.device,
            ctx.dtype,
            prefix,
            heads,
            torch.get_autocast_dtype(ctx.device.type) if torch.is_autocast_enabled(ctx.device.type) else None,
            module.k.weight.dtype,
            module.v.weight.dtype,
            module.k.weight.device,
        )
        entry = self.entries.get(module)
        if entry and entry.layout != layout:
            self.nbytes -= self.entries.pop(module).nbytes
            entry = None

        if entry and entry.generation == self.generation:
            self.stats["plan_hits"] += 1
            pair = entry.pair
        else:
            self.stats["plan_misses"] += 1
            lifetime = self.config.mode == "lifetime"
            static = ()
            if entry and lifetime:
                self.stats["static_hits"] += 1
                pair, static = entry.pair, entry.static
                if static_len < total:
                    if self.config.dynamic_projection == "full":
                        # Shape control for backends with different GEMM accumulation on a single row.
                        dynamic = tuple(t.narrow(axis, static_len, total - static_len) for t in project(ctx))
                    else:
                        dynamic = project(ctx[:, static_len:])
                    if self.config.storage == "inplace":
                        for dst, src in zip(pair, dynamic):
                            dst.narrow(axis, static_len, total - static_len).copy_(src)
                    else:
                        if heads:
                            # Keep token-major backing storage and the native SDPA strides.
                            pair = tuple(
                                torch.cat((s.transpose(1, 2), d.transpose(1, 2)), dim=1).transpose(1, 2)
                                for s, d in zip(static, dynamic)
                            )
                        else:
                            pair = tuple(torch.cat((s, d), dim=axis) for s, d in zip(static, dynamic))
            else:
                pair = project(ctx)
                if self.config.max_cache_mib is not None:
                    needed = allocated(*pair)
                    if lifetime and self.config.storage == "concat" and static_len < total:
                        needed += sum(t.narrow(axis, 0, static_len).numel() * t.element_size() for t in pair)
                    if self.nbytes + needed > self.config.max_cache_mib * 1024**2:
                        self.stats["capacity_bypasses"] += 1
                        return pair
                if lifetime:
                    self.stats["static_misses"] += 1
                    if self.config.storage == "concat" and static_len < total:
                        static = tuple(t.narrow(axis, 0, static_len).clone() for t in pair)
            size = allocated(*pair, *static)
            used = self.nbytes - (entry.nbytes if entry else 0)
            limit = self.config.max_cache_mib
            if limit is None or used + size <= limit * 1024**2:
                self.entries[module] = Entry(layout, self.generation, pair, static, size)
                self.nbytes = used + size
            else:
                self.stats["capacity_bypasses"] += 1

        if self.config.verify:
            reference = project(ctx, diagnostic=True)
            for value, ref in zip(pair, reference):
                if not torch.equal(value.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)):
                    err = (value.float() - ref.float()).abs().max().item()
                    raise ValueError(
                        f"conditioning K/V differs from native projection (max_abs={err:g}); "
                        "compare dynamic_projection=full or plan mode"
                    )
        return pair


class Runtime:
    """Lease one persistent context; overlapping requests compute native K/V without retaining buffers."""

    def __init__(self, config):
        self.config = config
        self.active = ContextVar("conditioning_kv", default=None)
        self.lock = Lock()
        self.episode = 0
        self.cache = Cache(config)
        self.busy = False

    def begin_episode(self):
        with self.lock:
            self.episode += 1
            if not self.busy:
                self.cache.begin_episode()

    @contextmanager
    def begin_plan(self, key):
        with self.lock:
            cache = self.cache
            episode = self.episode
            persistent = not self.busy
            if persistent:
                self.busy = True
            else:
                cache = Cache(replace(self.config, mode="disabled"))
        token = self.active.set(cache)
        try:
            cache.begin_plan(key)
            yield cache
        except BaseException:
            cache.clear()
            raise
        finally:
            self.active.reset(token)
            with self.lock:
                if persistent:
                    self.busy = False
                    if episode != self.episode:
                        cache.begin_episode()

    def instrument(self, module, name, device):
        """Attach opt-in timers. The architecture calls its own forward directly."""
        forward = module.forward

        @wraps(forward)
        def measured(*args, **kwargs):
            cache = self.active.get()
            if cache is None:
                return forward(*args, **kwargs)
            with cache.measure(name, device):
                return forward(*args, **kwargs)

        module.forward = measured

    @torch.compiler.disable
    def project(self, module, ctx, heads=False):
        cache = self.active.get()
        if cache is not None and not module.training and not torch.is_grad_enabled():
            return cache.get_or_compute_kv(module, ctx, heads)
        pair = module.norm_k(module.k(ctx)), module.v(ctx)
        if heads:
            return tuple(t.unflatten(-1, (module.num_heads, -1)).transpose(1, 2) for t in pair)
        return pair
