import json
from collections import Counter
from pathlib import Path
import unittest

import torch

from .adapter import attach
from .instruction import prompt_cache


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
    training = False

    def __init__(self):
        self.mot = Stack()
        self.infer_action_scheduler = Scheduler()
        self.encoded = []

    def _encode_input_image_latents_tensor(self, x):
        return x

    def encode_prompt(self, prompt):
        self.encoded.append(prompt)
        return torch.full((1, 2, 3), float(len(prompt))), torch.ones(1, 2, dtype=torch.bool)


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
                        self.assertEqual(sum(count.values()), 10)
                        # The first plan is dense. A gripper jump forces a dense plan only
                        # for the adaptive controller; fixed schedules keep their pattern.
                        dense = plan == 0 or mode == "trace" or (plan == 2 and mode == "adaptive_2d")
                        if dense:
                            self.assertEqual(count["full"], 10)
                        else:
                            self.assertLess(count["full"], 10)
                            for axis in ("step", "chunk"):
                                if mode == "cross_" + axis:
                                    self.assertEqual(count[axis], 10 - count["full"])
                        self.assertEqual(state["rr"]["refresh"],
                                         "warmup" if plan == 0 else "event" if plan == 2 and mode == "adaptive_2d" else None)
                self.assertNotIn("forward_action_with_video_cache_tensor", vars(model.mot))
                self.assertEqual(any(k == "pair" for k, _ in rows), mode == "trace")
                json.dumps([kw for _, kw in rows], allow_nan=False)

    def test_prompt_cache(self):
        model = FastWAM()
        state = {}
        with prompt_cache(model, True, state) as stats:
            first = model.encode_prompt("A")
            self.assertIs(model.encode_prompt("A"), first)
            state["reference"] = True
            self.assertIsNot(model.encode_prompt("A"), first)
            state["reference"] = False
            other = model.encode_prompt("BB")
            self.assertFalse(torch.equal(other[0], first[0]))
            self.assertEqual(stats, dict(text_hits=1, text_misses=2))
        self.assertEqual(model.encoded, ["A", "A", "BB"])
        self.assertNotIn("encode_prompt", vars(model))
        with prompt_cache(model, False, state) as stats:
            self.assertIsNone(stats)
