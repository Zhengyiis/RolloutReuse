"""Launch from the FastWAM repository with bash fastwam_rr2d/evaluate.sh."""
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import hydra
import numpy as np
import torch

from .adapter import attach
from .instruction import instruction_cache, prompt_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/libero"))
from experiments.libero import eval_libero_single as evaluator


@hydra.main(version_base="1.3", config_path=str(ROOT / "configs"), config_name="sim_libero")
def main(cfg):
    mode = os.environ["RR_MODE"]
    if mode not in {"baseline", "trace", "cross_step", "cross_chunk", "fixed_2d", "adaptive_2d"}:
        raise ValueError(f"Unknown mode {mode}")
    kv_mode = os.environ.get("RR_KV", "off")
    refresh = os.environ.get("RR_KV_REFRESH", "split")
    # The instruction cache also reuses the text-encoder output unless RR_TEXT=off.
    text_mode = os.environ.get("RR_TEXT", "off" if kv_mode == "off" else "on")
    if text_mode not in {"on", "off"}:
        raise ValueError("Expected RR_TEXT=on|off")
    atol = float(os.environ.get("RR_PAIR_ATOL", "0"))
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("RR_PAIR_ATOL must be finite and nonnegative")
    ev = cfg.EVALUATION
    if (ev.compile_action_infer or ev.visualize_future_video or ev.get("residual_cache", "none") != "none"
            or cfg.seed is None or int(ev.env_num) != 1):
        raise ValueError("Select eager action-only evaluation, one environment, fixed seed and native residual cache disabled")
    paired = os.environ.get("RR_PAIR", "0") == "1"
    detail = os.environ.get("RR_DETAIL", "0") == "1"
    settings = json.loads(Path(os.environ.get("RR_SETTINGS", Path(__file__).with_name("settings.json"))).read_text())
    path = Path(ev.output_dir)
    path.mkdir(parents=True, exist_ok=True)
    episode = evaluator.run_single_episode
    predict = evaluator._predict_action_chunk
    with (path / "decisions.jsonl").open("x", buffering=1) as stream:
        def write(kind, **fields):
            print(json.dumps(dict(kind=kind, **fields), allow_nan=False), file=stream)

        write("run", mode=mode, kv_mode=kv_mode, kv_refresh=refresh, text_cache=text_mode, pair_atol=atol, paired=paired, detail=detail, settings=settings,
              suite=ev.task_suite_name, task=ev.task_id, seed=cfg.seed, checkpoint=str(cfg.ckpt),
              steps=int(ev.num_inference_steps), replan_steps=int(ev.replan_steps))
        def run_episode(**kwargs):
            model = kwargs["model"]
            idx = kwargs["episode_idx"]
            state = dict(detail=detail)
            chunk = 0
            def emit(kind, **fields):
                write(kind, episode=idx, **fields)

            def measured(**args):
                nonlocal chunk
                state.update(counts=Counter(), instruction=args["task_description"], rr={})
                text_before = dict(text) if text is not None else {}
                if mode != "baseline":
                    state["proprio"] = evaluator._extract_sim_state(args["obs"])
                device = torch.device(args["model_device"])
                def sync():
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                sync()
                start = perf_counter()
                state.update(kv_active=True, kv_encoded=False)
                try:
                    result = predict(**args)
                finally:
                    state["kv_active"] = False
                sync()
                ms = (perf_counter() - start) * 1000
                peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                kv_stats = {}
                if kv is not None:
                    if not state["kv_encoded"] or not kv.stats["kv_projection_pairs"] and not kv.stats["static_hits"]:
                        raise RuntimeError("Instruction K/V did not visit the expected model path")
                    kv_stats = kv.report()
                if text is not None:
                    kv_stats.update({name: value - text_before[name] for name, value in text.items()})
                counts = state["counts"]
                if mode == "baseline":
                    counts["full"] = int(ev.num_inference_steps)
                if sum(counts.values()) != int(ev.num_inference_steps):
                    raise RuntimeError("Unexpected action stack invocation count")
                comparison = {}
                if paired:
                    state["reference"] = True
                    try:
                        dense = predict(**args)[0]
                    finally:
                        state["reference"] = False
                    err = (result[0] - dense)[:int(ev.replan_steps)]
                    max_error = float(np.max(np.abs(result[0] - dense)))
                    comparison = dict(max_action_error=max_error, exact=bool(np.array_equal(result[0], dense)),
                                      prefix_rmse=float(np.sqrt(np.mean(err**2))))
                    if (chunk == 0 or mode in {"baseline", "trace"}) and not (max_error <= (atol if kv_mode != "off" else 0.0)):
                        raise RuntimeError(f"Dense equivalence failed in episode {idx}, plan {chunk}, max error {max_error}")
                emit("plan", chunk=chunk, wall_ms=ms, peak_allocated_bytes=peak, full=counts["full"], step=counts["step"],
                     cross_chunk=counts["chunk"], **state["rr"], **kv_stats, **comparison)
                chunk += 1
                return result

            context = nullcontext() if mode == "baseline" else attach(model, mode, settings, state, emit)
            with prompt_cache(model, text_mode == "on", state) as text, \
                    instruction_cache(model, kv_mode, refresh, state) as kv, context, \
                    patch.object(evaluator, "_predict_action_chunk", measured):
                result = episode(**kwargs)
            emit("episode", success=bool(result[0]), plans=chunk)
            return result

        with patch.object(evaluator, "run_single_episode", run_episode):
            evaluator.eval_single_process.__wrapped__(cfg)


if __name__ == "__main__":
    main()
