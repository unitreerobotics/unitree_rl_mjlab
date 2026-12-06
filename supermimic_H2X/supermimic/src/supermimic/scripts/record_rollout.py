# SuperMimic x H2X. Builds on SuperMimic (github.com/HybridRobotics/supermimic)
# and mjlab (github.com/mujocolab/mjlab), both Apache-2.0.
"""Record a policy rollout (physics) next to its reference motion as an mp4.

The left half is the robot driven by the actor in MuJoCo-Warp with nominal
randomization (as in ``evaluate.py``); the right half is the reference motion
the actor is tracking. Each half has a camera that follows its own pelvis.

  MUJOCO_GL=egl python src/supermimic/scripts/record_rollout.py \
    SuperMimic-GenCoord-H2X --checkpoint logs/<task>/<run>/checkpoints/<ckpt> \
    --start-s 40 --duration-s 30 --output rollout.mp4
"""

from __future__ import annotations

from dataclasses import dataclass

import mediapy
import mjlab
import mjlab.tasks  # noqa: F401
import mujoco
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.representations import extract_actor_goal
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.evaluate import nominal_randomization
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.local_run import (
  WORLD_MODEL_FILE,
  expand_motion_source,
  load_run_config,
  resolve_checkpoint,
)
from supermimic.utils.sim_health import quiet_solver_limit_warnings


@dataclass
class RecordConfig:
  checkpoint: str
  output: str = "rollout.mp4"
  motion_file: str | None = None
  """Defaults to the run's motion file."""
  start_s: float = 0.0
  start_frame: int | None = None
  """Motion frame to start from; overrides ``start_s``."""
  duration_s: float = 30.0
  width: int = 480
  height: int = 540
  camera_distance: float = 3.0
  camera_azimuth: float = 120.0
  """Degrees relative to the pelvis heading (90 = left side view)."""
  device: str | None = None


def _heading_deg(quat_wxyz: np.ndarray) -> float:
  w, x, y, z = quat_wxyz
  return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def record(task_id: str, cfg: RecordConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  run_dir, checkpoint_dir = resolve_checkpoint(cfg.checkpoint)
  run_config = load_run_config(run_dir)
  runner_cfg = load_runner_cfg(run_config)
  check_representation_matches(task_id, runner_cfg.representation)
  source = cfg.motion_file or run_config.get("motion_file")
  if not source:
    raise ValueError("The run has no motion file; pass --motion-file")
  files = expand_motion_source(source)

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.commands["motion"].motion_file = files[0]
  nominal_randomization(env_cfg)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  base_env = env.unwrapped
  quiet_solver_limit_warnings(base_env.sim)
  wm = build_world_model(runner_cfg, env, device)
  wm.load_bundle(torch.load(checkpoint_dir / WORLD_MODEL_FILE, map_location=device))
  representation = wm.representation
  actor = build_actor(runner_cfg, wm, device)
  actor.set_slot_mix({"motion": 1.0})
  actor.load_state_dict(torch.load(checkpoint_dir / "actor.pt", map_location=device))
  actor.eval()

  motion_cmd = base_env.command_manager.get_term("motion")
  fps = 1.0 / base_env.step_dt
  start = cfg.start_frame if cfg.start_frame is not None else int(cfg.start_s * fps)
  motion_cmd.reset_to_frame(torch.tensor([0], device=device), start)
  base_env.scene.write_data_to_sim()
  base_env.sim.forward()
  base_env.sim.sense()
  base_env.observation_manager.compute(update_history=True)

  model = base_env.sim.mj_model
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, cfg.width)
  model.vis.global_.offheight = max(model.vis.global_.offheight, cfg.height)
  data = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, cfg.height, cfg.width)
  robot = base_env.scene["robot"]
  free_q = robot.indexing.free_joint_q_adr.cpu().numpy()
  joint_q = robot.indexing.joint_q_adr.cpu().numpy()
  pelvis = robot.indexing.root_body_id

  def render(qpos: np.ndarray) -> np.ndarray:
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [data.xpos[pelvis][0], data.xpos[pelvis][1], 0.75]
    cam.distance = cfg.camera_distance
    cam.elevation = -12
    cam.azimuth = _heading_deg(data.xquat[pelvis]) + cfg.camera_azimuth
    renderer.update_scene(data, cam)
    return renderer.render()

  proprio = representation.actor_obs_mode == "proprio"
  sim_ctx = wm.sim_context.read(base_env)
  history = None
  obs = env.get_observations()
  frames = []
  sep = np.full((cfg.height, 6, 3), 255, np.uint8)
  num_steps = int(cfg.duration_s * fps)
  fell_at = None
  with torch.inference_mode():
    for step in range(num_steps):
      qpos = base_env.sim.data.qpos[0].cpu().numpy().astype(np.float64)
      ref = qpos.copy()
      ref[free_q] = np.concatenate(
        [
          motion_cmd.anchor_pos_w[0].cpu().numpy(),
          motion_cmd.anchor_quat_w[0].cpu().numpy(),
        ]
      )
      ref[joint_q] = motion_cmd.joint_pos[0].cpu().numpy()
      frames.append(np.concatenate([render(qpos), sep, render(ref)], 1))

      rep_state = representation.represent(obs["full_state"])
      sensor = representation.compute_actor_sensor(
        rep_state, sim_ctx, sim_actor_obs=obs["actor"] if proprio else None
      )
      if history is None:
        history = sensor.unsqueeze(1).repeat(1, actor.history_length, 1)
      else:
        history = torch.cat([history[:, 1:], sensor.unsqueeze(1)], dim=1)
      goal = extract_actor_goal(obs["goal"])
      actions = actor(build_actor_obs_td({"motion": goal}, history))
      obs, _, dones, _ = env.step(actions)
      if bool(dones[0]) and fell_at is None:
        fell_at = step
        break
  mediapy.write_video(cfg.output, frames, fps=fps)
  status = f"episode ended at step {fell_at}" if fell_at is not None else "no reset"
  print(f"[INFO] wrote {cfg.output}: {len(frames)} frames at {fps:g} fps ({status})")


def main() -> None:
  task_id, rest = tyro.cli(
    tyro.extras.literal_type_from_choices(list_tasks()),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  record(task_id, tyro.cli(RecordConfig, args=rest, config=mjlab.TYRO_FLAGS))


if __name__ == "__main__":
  main()
