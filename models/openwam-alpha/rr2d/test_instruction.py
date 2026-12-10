import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from openwam.deploy.engine import JointInferenceEngine
from openwam.model.architectures.dual_system import DualSystemSelfAttnArchitecture
from .serve import install
from openwam.model.video_backbone.wan.models.dit import WanModel
from openwam.model.video_backbone.wan_backbone import Wan22Ti2v


def small_engine(mode, refresh):
    torch.manual_seed(15)
    arch = DualSystemSelfAttnArchitecture(
        dict(
            action_dim=7,
            dim=32,
            ffn_dim=64,
            num_heads=2,
            video_dim=48,
            text_dim=32,
            bridge_layers=(0,),
            use_proprioception=True,
            state_dim=10,
            attention_mask_mode="mutual",
        )
    )
    model = WanModel(
        dim=48,
        in_dim=4,
        ffn_dim=96,
        out_dim=4,
        text_dim=32,
        freq_dim=32,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=2,
        num_layers=1,
        has_image_input=False,
        seperated_timestep=True,
        fuse_vae_embedding_in_latents=True,
    )
    vb = Wan22Ti2v(
        SimpleNamespace(dit=model, motion_controller=None, vace=None, scheduler=arch.action_scheduler), text_dim=32
    )
    arch.video_backbone = vb
    arch.set_dtype_device(torch.float32, torch.device("cpu"))
    arch.eval()
    arch.build_mot_driver()
    context = torch.randn(1, 7, 32)
    latents = torch.randn(1, 4, 3, 4, 4)

    def prepare(prompt, **unused):
        return dict(
            latents=latents.clone(),
            context=context + (prompt == "B"),
            seq_lens=torch.tensor([4]),
            first_frame_latents=latents[:, :, :1],
            fuse_vae_embedding_in_latents=True,
        )

    vb.preprocess_input_for_inference = prepare
    engine = JointInferenceEngine(
        OmegaConf.create(
            dict(
                inference=dict(denoise_steps=6, num_frames=5),
                optimization=dict(
                    decode_video=False,
                    conditioning_kv_cache=dict(
                        enabled=mode != "disabled",
                        mode=mode,
                        storage="inplace",
                        profiling=False,
                        dynamic_projection=refresh,
                        verify=False,
                    ),
                ),
            )
        ),
        arch,
    )

    return engine

@pytest.mark.parametrize("refresh", ["full", "split"])
def test_combined_model(monkeypatch, refresh):
    def run(kv, mode):
        engine = small_engine(kv, refresh)
        runtime = engine.conditioning_runtime
        server = SimpleNamespace(engine=engine, reset=lambda: runtime.begin_episode() if runtime else None)
        log = io.StringIO()
        cfg = json.loads(Path(__file__).with_name("settings.json").read_text())
        # Exercise the actual skip path regardless of production calibration.
        cfg.update(gate=None, max_sigma_gap=1, event_limit=1e6, gripper_event=1e6)
        monkeypatch.setenv("RR_KV", "off" if kv == "disabled" else kv)
        install(server, mode, cfg, log)
        outputs = []
        for i, prompt in enumerate(("A","A","B","B")):
            if i in (0,3):
                server.reset()
            outputs.append(torch.as_tensor(engine.generate(dict(prompt=prompt, seed=42,
                                        proprio=[i*.001]*10))["actions"]))
        return torch.stack(outputs), [json.loads(s) for s in log.getvalue().splitlines()]
    dense, _ = run("disabled","baseline")
    kv_only, rows = run("lifetime","baseline")
    torch.testing.assert_close(dense, kv_only, atol=3e-6, rtol=3e-5)
    residual, _ = run("disabled","cross_chunk")
    combined, rows = run("lifetime","cross_chunk")
    torch.testing.assert_close(combined, residual, atol=3e-6, rtol=3e-5)
    assert rows[1]["chunk_count"] > 0 and rows[1]["static_hits"] > 0 and rows[1]["plan_hits"] > 0
    assert all(rows[i]["static_hits"] == 0 for i in (0,2,3))


def test_static_scene_reuse(monkeypatch):
    """With an unchanged observation and the shared noise seed, bank reuse reproduces dense actions."""
    monkeypatch.setenv("RR_KV", "off")
    def run(mode):
        engine = small_engine("disabled", "split")
        server = SimpleNamespace(engine=engine, reset=lambda: None)
        log = io.StringIO()
        cfg = json.loads(Path(__file__).with_name("settings.json").read_text())
        cfg["budget"]["step"] = [0, 0]
        install(server, mode, cfg, log)
        server.reset()
        actions = [torch.as_tensor(engine.generate(dict(prompt="A", seed=42, proprio=[0.]*10))["actions"])
                   for _ in range(4)]
        return torch.stack(actions), [json.loads(s) for s in log.getvalue().splitlines()]
    dense, _ = run("baseline")
    cached, rows = run("adaptive_2d")
    torch.testing.assert_close(cached, dense, atol=1e-5, rtol=1e-4)
    assert [r["refresh"] for r in rows] == ["warmup", None, None, None]
    assert all(r["chunk_count"] == r["planned_chunk"] > 0 for r in rows[1:])
