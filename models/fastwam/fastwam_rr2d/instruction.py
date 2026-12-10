"""Episode-local instruction projections for the single-environment LIBERO runner."""
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import torch
from rollout_reuse.conditioning_kv import Cache, Config


@contextmanager
def prompt_cache(model, enabled, state):
    """Encode each instruction once per episode and return the same embedding on later plans."""
    if not enabled:
        yield None
        return
    if type(model).__name__ != "FastWAM":
        raise ValueError("Instruction embedding reuse requires the original FastWAM policy")
    encode = model.encode_prompt
    memo = {}
    stats = dict(text_hits=0, text_misses=0)

    @wraps(encode)
    def encode_prompt(prompt):
        if state.get("reference") or not isinstance(prompt, str) or model.training:
            return encode(prompt)
        if prompt not in memo:
            memo.clear()
            memo[prompt] = encode(prompt)
            stats["text_misses"] += 1
        else:
            stats["text_hits"] += 1
        return memo[prompt]

    with patch.object(model, "encode_prompt", encode_prompt):
        yield stats


@contextmanager
def instruction_cache(model, mode, refresh, state):
    if mode == "off":
        yield None
        return
    if mode not in {"plan", "lifetime"} or type(model).__name__ != "FastWAM":
        raise ValueError("Instruction K/V requires the original FastWAM eager action-only policy")
    from fastwam.models.wan22.wan_video_dit import flash_attention

    cache = Cache(Config(mode=mode, dynamic_projection=refresh))
    encode = model.encode_prompt
    append = model._append_proprio_to_context

    @wraps(encode)
    def encode_prompt(prompt):
        raw, mask = encode(prompt)
        if not state.get("reference"):
            if not isinstance(prompt, str) or model.training or torch.is_grad_enabled():
                raise ValueError("Expected one instruction and eval-mode inference")
            stream = torch.cuda.current_stream(raw.device).cuda_stream if raw.is_cuda else None
            cache.begin_plan((prompt, stream, torch.is_inference_mode_enabled(),
                              torch.get_float32_matmul_precision()))
            state["kv_encoded"] = True
        return raw, mask

    @wraps(append)
    def append_proprio(context, context_mask, proprio):
        out = append(context, context_mask, proprio)
        if not state.get("reference"):
            if not state.get("kv_encoded"):
                raise RuntimeError("LIBERO K/V requires model-encoded instructions")
            length = out[0].size(1)
            if length not in (context.size(1), context.size(1) + 1):
                raise ValueError("Unexpected FastWAM conditioning layout")
            # Defer final boundary binding until this call so persistent entries
            # see the same layout on every plan.
            cache.bind_context({"context": context, "context_mask": context_mask}, length > context.size(1))
        return out

    def cached_forward(module):
        native = module.forward
        @wraps(native)
        def forward(x, ctx, ctx_mask=None):
            if state.get("reference") or not state.get("kv_active"):
                return native(x, ctx, ctx_mask=ctx_mask)
            if cache.boundary is None:
                raise RuntimeError("No instruction boundary for this plan")
            q = module.norm_q(module.q(x))
            k, v = cache.get_or_compute_kv(module, ctx)
            mixed = flash_attention(q=q, k=k, v=v, num_heads=module.num_heads, ctx_mask=ctx_mask)
            return module.o(mixed)
        return forward

    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "encode_prompt", encode_prompt))
        stack.enter_context(patch.object(model, "_append_proprio_to_context", append_proprio))
        for expert in (model.video_expert, model.action_expert):
            for block in expert.blocks:
                attn = block.cross_attn
                stack.enter_context(patch.object(attn, "forward", cached_forward(attn)))
        yield cache
