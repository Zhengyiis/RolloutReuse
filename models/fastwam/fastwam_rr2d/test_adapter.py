import json
from collections import Counter
from pathlib import Path
import unittest

import torch

from .adapter import attach


class Scheduler:
    num_train_timesteps = 1000

    def build_inference_schedule(self):
        return torch.arange(10, 0, -1), torch.full((10,), -0.1)


class Stack:
    def __init__(self):
        self.calls = 0

    def forward_action_with_video_cache_tensor(self, action_tokens, **kwargs):
        self.calls += 1
        return action_tokens + 2


class FastWAM:
    def __init__(self):
        self.mot = Stack()
        self.infer_action_scheduler = Scheduler()

    def _encode_input_image_latents_tensor(self, x):
        return x


class TestIntegration(unittest.TestCase):
    def test_execution_and_reset(self):
        cfg = json.loads(Path(__file__).with_name("settings.json").read_text())
        x = torch.ones(1, 4, 3)
        for mode in ("trace", "cross_step", "cross_chunk", "fixed_2d", "adaptive_2d"):
            with self.subTest(mode=mode):
                model = FastWAM()
                state = dict(proprio=torch.ones(8), instruction="test", detail=True)
                rows = []
                with attach(model, mode, cfg, state, lambda kind, **kw: rows.append((kind, kw))):
                    for plan in range(3):
                        state["counts"] = Counter()
                        if plan == 2:
                            state["proprio"] = torch.zeros(8)
                        model._encode_input_image_latents_tensor(x)
                        model.infer_action_scheduler.build_inference_schedule()
                        calls = model.mot.calls
                        for _ in range(10):
                            y = model.mot.forward_action_with_video_cache_tensor(
                                action_tokens=x, action_context=x, action_attention_mask=x)
                            self.assertTrue(torch.equal(y, x+2))
                        count = state["counts"]
                        self.assertEqual(count["full"], model.mot.calls - calls)
                        if plan != 1 or mode == "trace":
                            self.assertEqual(count["full"], 10)
                        else:
                            self.assertLess(count["full"], 10)
                            if mode.startswith("cross_"):
                                self.assertGreater(count[mode.split("_")[1]], 0)
                self.assertNotIn("forward_action_with_video_cache_tensor", vars(model.mot))
                self.assertEqual(any(k == "pair" for k, _ in rows), mode == "trace")
