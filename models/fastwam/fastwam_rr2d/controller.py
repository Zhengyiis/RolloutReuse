"""Bind the LIBERO state layout used by fastwam."""
from rollout_reuse.controller import Controller as ResidualController
from rollout_reuse.controller import compare, fingerprint, relative, sample, similarity

__all__ = ["Controller", "compare", "fingerprint", "relative", "sample", "similarity"]


class Controller(ResidualController):
    def __init__(self, cfg, mode):
        super().__init__(cfg, mode, rotation_dim=3, gripper_dim=2)
