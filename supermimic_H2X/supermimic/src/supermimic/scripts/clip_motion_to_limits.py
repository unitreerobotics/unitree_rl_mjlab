# SuperMimic x H2X. Builds on SuperMimic (github.com/HybridRobotics/supermimic)
# and mjlab (github.com/mujocolab/mjlab), both Apache-2.0.
"""Clip a motion's joint angles to the robot's soft joint limits.

The ``joint_limit`` reward penalizes positions outside the soft limits
(``soft_joint_pos_limit_factor`` x the model range, centred), so a reference
outside them is penalized whatever the policy does, and joints that follow the
reference (H2X head and wrists) are driven into the limit. Joint velocities are
recomputed from the clipped positions; the root is unchanged.

  python src/supermimic/scripts/clip_motion_to_limits.py SuperMimic-GenCoord-H2X \
    --input in_motion.npz --output out_motion.npz
"""

from __future__ import annotations

from dataclasses import dataclass

import mjlab
import mjlab.tasks  # noqa: F401
import mujoco
import numpy as np
import tyro
from mjlab.scene import Scene
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic.tasks  # noqa: F401


@dataclass
class ClipConfig:
  input: str
  output: str
  soft_factor: float | None = None
  """Fraction of the model range kept; defaults to the robot cfg's soft factor."""


def soft_limits(task_id: str, factor: float | None) -> tuple[dict, float]:
  cfg = load_env_cfg(task_id, play=True)
  robot_cfg = cfg.scene.entities["robot"]
  if factor is None:
    factor = robot_cfg.articulation.soft_joint_pos_limit_factor
  model = Scene(cfg.scene, device="cpu").compile()
  limits = {}
  for j in range(model.njnt):
    if not model.jnt_limited[j]:
      continue
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j).split("/")[-1]
    lo, hi = model.jnt_range[j]
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * factor
    limits[name] = (mid - half, mid + half)
  return limits, factor


def main() -> None:
  task_id, rest = tyro.cli(
    tyro.extras.literal_type_from_choices(list_tasks()),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  cfg = tyro.cli(ClipConfig, args=rest, config=mjlab.TYRO_FLAGS)
  limits, factor = soft_limits(task_id, cfg.soft_factor)
  data = dict(np.load(cfg.input))
  names = [str(n) for n in data["joint_names"]]
  fps = float(np.asarray(data["fps"]).reshape(-1)[0])
  jp = data["joint_pos"].astype(np.float64)
  lo = np.array([limits[n][0] for n in names])
  hi = np.array([limits[n][1] for n in names])
  clipped = np.clip(jp, lo, hi)
  print(f"soft limit factor {factor}; per-joint changes (frames clipped, max rad):")
  for k, n in enumerate(names):
    diff = np.abs(clipped[:, k] - jp[:, k])
    if diff.max() > 0:
      print(f"  {n:28s} {100 * (diff > 0).mean():5.1f}%  {diff.max():.3f}")
  data["joint_pos"] = clipped.astype(np.float32)
  data["joint_vel"] = np.gradient(clipped, 1.0 / fps, axis=0).astype(np.float32)
  np.savez(cfg.output, **data)
  print(f"wrote {cfg.output}")


if __name__ == "__main__":
  main()
