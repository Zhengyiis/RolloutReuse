"""Exercise real FastWAM inference, with synthetic image/text encoders and small weights."""
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path

import pytest
import torch

from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import WanVideoDiT
from .adapter import attach
from .instruction import instruction_cache


def tiny_policy():
    torch.manual_seed(13)
    common = dict(hidden_dim=32, ffn_dim=48, freq_dim=16, text_dim=16,
                  eps=1e-6, num_heads=2, attn_head_dim=24, num_layers=2)
    video = WanVideoDiT(**common, in_dim=4, out_dim=4, patch_size=(1, 2, 2),
                        has_image_input=False, seperated_timestep=True,
                        video_attention_mask_mode="first_frame_causal")
    action = ActionDiT(**common, action_dim=7)
    model = FastWAM(video, action, MoT(dict(video=video, action=action)),
                    torch.nn.Identity(), text_dim=16, proprio_dim=8).eval()
    latent = torch.randn(1,4,1,4,4)
    text = torch.randn(1,6,16)
    model._encode_input_image_latents_tensor = lambda **kwargs: latent
    model.encode_prompt = lambda prompt: (text + (prompt == "B"), torch.ones(1,6,dtype=torch.bool))
    return model


@pytest.mark.parametrize("refresh", ["full","split"])
@torch.no_grad()
def test_instruction_and_residual(refresh):
    model = tiny_policy()
    image = torch.zeros(1,3,16,16)
    cfg = json.loads(Path(__file__).with_name("settings.json").read_text())
    cfg["thresholds"] = {axis: [-1,-1,1e6,1e6] for axis in ("step","chunk")}
    cfg.update(max_sigma_gap=1, event_limit=1e6, gripper_event=1e6)
    def rollout(mode, residual):
        state = dict(detail=False, kv_active=True)
        rr = attach(model, "cross_chunk", cfg, state, None) if residual else nullcontext()
        actions, reports = [], []
        with instruction_cache(model, mode, refresh, state) as kv, rr:
            for i, prompt in enumerate(("A","A","B")):
                prop = torch.full((8,), i*.001)
                state.update(counts=Counter(), instruction=prompt, proprio=prop, kv_encoded=False)
                args = dict(prompt=prompt, input_image=image, action_horizon=5,
                            proprio=prop, seed=42, num_inference_steps=6)
                actions.append(model.infer_action(**args)["action"])
                if kv is not None:
                    before = kv.report()
                    state["reference"] = True
                    native = model.infer_action(**args)["action"]
                    state["reference"] = False
                    assert kv.report() == before
                    if not residual:
                        torch.testing.assert_close(native, actions[-1], atol=2e-6, rtol=2e-5)
                    reports.append(before)
                if i == 1 and residual:
                    assert state["counts"]["chunk"] > 0
        return torch.stack(actions), reports

    for residual in (False, True):
        native, _ = rollout("off", residual)
        for mode in ("plan","lifetime"):
            cached, stats = rollout(mode, residual)
            torch.testing.assert_close(native, cached, atol=2e-6, rtol=2e-5)
            assert stats[0]["projected_tokens"] == stats[2]["projected_tokens"] == 28
            assert stats[1]["static_hits"] == (4 if mode == "lifetime" else 0)
            assert stats[1]["projected_tokens"] == (4 if mode == "lifetime" and refresh == "split" else 28)
            assert stats[1]["plan_hits"] > 0
