# Modified for SuperMimic x H2X (see the top-level README). Original: github.com/HybridRobotics/supermimic, Apache-2.0.
"""Shared utilities for training scripts."""

from __future__ import annotations

import os

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends


def resolve_motion_arg(motion_file: str) -> str | list[str]:
  """``motion_file`` as absolute path(s); comma-separated paths become a list.

  A single entry may also be a glob or a ``pack_motions.py`` directory, which
  ``MotionLoader`` resolves.
  """
  paths = [
    os.path.abspath(os.path.expanduser(p.strip())) for p in motion_file.split(",")
  ]
  return paths if len(paths) > 1 else paths[0]


def setup_device(device: str | None = None) -> str:
  """Configure torch backends and resolve device."""
  configure_torch_backends()
  return device or ("cuda:0" if torch.cuda.is_available() else "cpu")


def create_env(
  env_cfg: ManagerBasedRlEnvCfg, num_envs: int, device: str
) -> RslRlVecEnvWrapper:
  """Set ``env_cfg.scene.num_envs`` and build a wrapped RL environment."""
  env_cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  return RslRlVecEnvWrapper(env)
