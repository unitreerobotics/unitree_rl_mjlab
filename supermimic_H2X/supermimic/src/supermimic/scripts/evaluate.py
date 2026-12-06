# Modified for SuperMimic x H2X (see the top-level README). Original: github.com/HybridRobotics/supermimic, Apache-2.0.
"""Failed-motion benchmark of a local SuperMimic checkpoint (paper Appendix F.1).

Every motion clip plays once from its first frame in its own environment, with
foot friction 1.0, no other domain randomization, no observation noise and the
deterministic actor. A clip fails when the rollout triggers a training
termination (anchor height or tilt) before the clip's last frame.

Normalized return (paper Section 4): the undiscounted sum of the per-step
reward over the full episode divided by the largest value it can take. The
per-step reward is dt-scaled; its maximum is dt times the sum of the positive
reward weights, and a full episode lasts the clip's frame count in env steps.
A fall ends the episode, so the missing steps contribute no reward.

  uv run src/supermimic/scripts/evaluate.py SuperMimic-GenCoord-G1 \
    --checkpoint logs/SuperMimic-GenCoord-G1/<RUN>
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mjlab
import mjlab.tasks  # noqa: F401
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
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.local_run import (
  WORLD_MODEL_FILE,
  expand_motion_source,
  load_run_config,
  resolve_checkpoint,
)
from supermimic.utils.sim_health import quiet_solver_limit_warnings

_FALL_TERMS = ("anchor_pos", "anchor_ori")
_ERROR_METRICS = ("error_body_pos", "error_body_rot", "error_joint_pos")


@dataclass
class EvalConfig:
  checkpoint: str
  """A checkpoint dir, a run dir (newest checkpoint) or a task log dir."""
  motion_file: str | None = None
  """Motion file(s) to evaluate instead of the run's (path, glob or comma list)."""
  device: str | None = None
  output: str | None = None
  """Result JSON path; defaults to ``<run>/eval/<checkpoint>.json``."""


def nominal_randomization(env_cfg) -> None:
  """Appendix F.1: foot friction 1.0, no other randomization, no sensor noise.

  The randomization events stay (the world model's sim context is built from
  them) but sample their nominal values.
  """
  events = env_cfg.events
  events["foot_friction"].params["ranges"] = (1.0, 1.0)
  if "base_com" in events:
    ranges = events["base_com"].params["ranges"]
    events["base_com"].params["ranges"] = {axis: (0.0, 0.0) for axis in ranges}
  if "encoder_bias" in events:
    events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
  for name in ("base_mass", "hand_mass"):
    if name in events:
      events[name].params["ranges"] = (0.0, 0.0)
  if "hand_com" in events:
    ranges = events["hand_com"].params["ranges"]
    events["hand_com"].params["ranges"] = {axis: (0.0, 0.0) for axis in ranges}
  for name in ("joint_friction", "joint_damping", "joint_armature"):
    if name in events:
      events[name].params["ranges"] = (1.0, 1.0)
  if "pd_gains" in events:
    events["pd_gains"].params["kp_range"] = (1.0, 1.0)
    events["pd_gains"].params["kd_range"] = (1.0, 1.0)
  env_cfg.observations["actor"].enable_corruption = False


def evaluate(task_id: str, cfg: EvalConfig) -> dict:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  run_dir, checkpoint_dir = resolve_checkpoint(cfg.checkpoint)
  print(f"[INFO] Evaluating checkpoint: {checkpoint_dir}")
  run_config = load_run_config(run_dir)
  runner_cfg = load_runner_cfg(run_config)
  check_representation_matches(task_id, runner_cfg.representation)

  source = cfg.motion_file or run_config.get("motion_file")
  if not source:
    raise ValueError("The run has no motion file; pass --motion-file")
  files = expand_motion_source(source)
  if not all(f.endswith(".npz") for f in files):
    raise ValueError("evaluate.py needs .npz motion files, one clip per file")

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = len(files)
  env_cfg.commands["motion"].motion_file = files if len(files) > 1 else files[0]
  nominal_randomization(env_cfg)

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  base_env = env.unwrapped
  quiet_solver_limit_warnings(base_env.sim)
  wm = build_world_model(runner_cfg, env, device)  # resets env
  wm.load_bundle(torch.load(checkpoint_dir / WORLD_MODEL_FILE, map_location=device))
  representation = wm.representation
  actor = build_actor(runner_cfg, wm, device)
  actor.set_slot_mix({"motion": 1.0})
  actor.load_state_dict(torch.load(checkpoint_dir / "actor.pt", map_location=device))
  actor.eval()

  # Env i plays clip i from its first frame.
  motion_cmd = base_env.command_manager.get_term("motion")
  motion = motion_cmd.motion
  ends = motion.motion_ends
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  for i, start in enumerate(starts.tolist()):
    motion_cmd.reset_to_frame(torch.tensor([i], device=device), start)
  base_env.scene.write_data_to_sim()
  base_env.sim.forward()
  base_env.sim.sense()
  base_env.observation_manager.compute(update_history=True)

  n = len(files)
  proprio = representation.actor_obs_mode == "proprio"
  sim_ctx = wm.sim_context.read(base_env)
  done = torch.zeros(n, dtype=torch.bool, device=device)
  failed = torch.zeros_like(done)
  steps = torch.zeros(n, dtype=torch.long, device=device)
  error_sums = {k: torch.zeros(n, device=device) for k in _ERROR_METRICS}
  returns = torch.zeros(n, device=device)
  max_step_reward = base_env.step_dt * sum(
    term.weight for term in env_cfg.rewards.values() if term.weight > 0.0
  )
  peak_step_reward = torch.zeros((), device=device)
  history: torch.Tensor | None = None
  frames = ends - starts
  obs = env.get_observations()
  with torch.inference_mode():
    for _ in range(int(frames.max())):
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
      obs, rewards, _, _ = env.step(actions)

      alive = ~done
      manager = base_env.termination_manager
      fell = torch.zeros_like(done)
      for term in _FALL_TERMS:
        fell |= manager.get_term(term).bool()
      clip_end = manager.get_term("motion_end").bool()
      for key in _ERROR_METRICS:
        error_sums[key] += torch.where(alive, motion_cmd.metrics[key], 0.0)
      returns += torch.where(alive, rewards, 0.0)
      torch.maximum(
        peak_step_reward, torch.where(alive, rewards, 0.0).max(), out=peak_step_reward
      )
      steps += alive.long()
      failed |= alive & fell
      done |= alive & (fell | clip_end)
      if bool(done.all()):
        break

  names = motion.motion_names
  per_clip = {}
  for i, name in enumerate(names):
    per_clip[name] = {
      "frames": int(frames[i]),
      "steps": int(steps[i]),
      "failed": bool(failed[i]),
      "completion": round(min(float(steps[i]) / int(frames[i]), 1.0), 4),
      "return": round(float(returns[i]), 4),
      "normalized_return": round(
        float(returns[i]) / (max_step_reward * int(frames[i])), 4
      ),
      **{
        f"mean_{k}": round(float(error_sums[k][i]) / max(int(steps[i]), 1), 4)
        for k in _ERROR_METRICS
      },
    }
  max_total = max_step_reward * float(frames.sum())
  result = {
    "checkpoint": str(checkpoint_dir),
    "task_id": task_id,
    "num_clips": n,
    "num_failed": int(failed.sum()),
    "success_rate": round(1.0 - int(failed.sum()) / n, 4),
    "normalized_return_mean": round(
      sum(r["normalized_return"] for r in per_clip.values()) / n, 4
    ),
    "normalized_return_frame_weighted": round(float(returns.sum()) / max_total, 4),
    "max_step_reward": max_step_reward,
    "peak_step_reward": float(peak_step_reward),
    "failed": [name for name, r in per_clip.items() if r["failed"]],
    "clips": per_clip,
  }
  for name, r in per_clip.items():
    status = "FAIL" if r["failed"] else "ok"
    print(
      f"{name:28s} {status:4s} {r['steps']:6d}/{r['frames']:6d} "
      f"norm_return={r['normalized_return']:.3f} "
      f"body_pos={r['mean_error_body_pos']:.3f} joint_pos={r['mean_error_joint_pos']:.3f}"
    )
  print(f"[RESULT] failed {result['num_failed']}/{n}: {result['failed']}")
  print(
    f"[RESULT] success_rate={result['success_rate']:.3f} "
    f"normalized_return mean={result['normalized_return_mean']:.4f} "
    f"frame-weighted={result['normalized_return_frame_weighted']:.4f} "
    f"(peak step reward {result['peak_step_reward']:.4f} <= max {max_step_reward:.4f})"
  )
  out = (
    Path(cfg.output) if cfg.output else run_dir / "eval" / f"{checkpoint_dir.name}.json"
  )
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(result, indent=1))
  print(f"[INFO] Wrote {out}")
  env.close()
  return result


def main() -> None:
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(list_tasks()),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  evaluate(
    chosen_task, tyro.cli(EvalConfig, args=remaining_args, config=mjlab.TYRO_FLAGS)
  )


if __name__ == "__main__":
  main()
