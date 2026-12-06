# Modified for SuperMimic x H2X (see the top-level README). Original: github.com/HybridRobotics/supermimic, Apache-2.0.
"""Play a SuperMimic multi-encoder actor against the sim."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.viewers import (
  SuperMimicNativeViewer,
  SuperMimicViserViewer,
  create_wm_vis_model,
)
from supermimic.utils.local_run import (
  WORLD_MODEL_FILE,
  expand_motion_source,
  load_run_config,
  resolve_checkpoint,
)
from supermimic.utils.sim_health import quiet_solver_limit_warnings


def _lan_urls(port: int) -> list[str]:
  """http URLs of this machine's LAN addresses for the viser page."""
  ips: set[str] = set()
  try:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.connect(("10.255.255.255", 1))  # no packet is sent
    ips.add(probe.getsockname()[0])
    probe.close()
  except OSError:
    pass
  try:
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
      ips.add(info[4][0])
  except OSError:
    pass
  return [f"http://{ip}:{port}" for ip in sorted(ips) if not ip.startswith("127.")]


@dataclass
class PlayConfig:
  checkpoint: str = ""
  """A checkpoint dir, a run dir (its newest checkpoint) or a task log dir such as
  ``logs/SuperMimic-GenCoord-H2X`` (newest run). Empty: ``logs/<task id>``."""
  motion_file: str | None = None
  """Motion file(s) to play instead of the run's: a path, glob or comma list."""
  initial_task: Literal["motion", "velocity"] = "motion"
  """Task selected when the viewer opens. Switch live via the GUI dropdown."""
  device: str | None = None
  num_steps_rollout: int = 1000000
  viewer: Literal["auto", "native", "viser"] = "viser"
  host: str = "0.0.0.0"
  """Address the viser web server binds to (0.0.0.0 = the whole LAN)."""
  port: int = 8080
  """Port of the viser web server; the next free port is used if it is taken."""


def play(task_id: str, cfg: PlayConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  print(f"[INFO] Loading environment: {task_id}")
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = True

  run_dir, checkpoint_dir = resolve_checkpoint(cfg.checkpoint or f"logs/{task_id}")
  print(f"[INFO] Loading checkpoint: {checkpoint_dir}")
  run_config = load_run_config(run_dir)
  runner_cfg = load_runner_cfg(run_config)
  check_representation_matches(task_id, runner_cfg.representation)
  if run_config.get("task_id") not in (None, task_id):
    print(f"[WARN] Run was trained on {run_config['task_id']}, playing {task_id}")

  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  motion_source = cfg.motion_file or run_config.get("motion_file")
  if not motion_source:
    raise ValueError("The run has no motion file; pass --motion-file")
  files = expand_motion_source(motion_source)
  command_term.motion_file = files if len(files) > 1 else files[0]
  motion_names = [Path(f).stem for f in files]
  print(f"[INFO] Using {len(files)} motion(s): {motion_names}")

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  quiet_solver_limit_warnings(env.unwrapped.sim)

  wm = build_world_model(runner_cfg, env, device)
  representation = wm.representation
  dynamics = wm.dynamics

  wm.load_bundle(torch.load(checkpoint_dir / WORLD_MODEL_FILE, map_location=device))
  dynamics.eval()

  actor = build_actor(runner_cfg, wm, device)
  actor.load_state_dict(torch.load(checkpoint_dir / "actor.pt", map_location=device))
  actor.eval()

  wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)

  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved = "native" if has_display else "viser"
  else:
    resolved = cfg.viewer
  print(f"[INFO] Starting viewer: {resolved}")

  if resolved == "native":
    SuperMimicNativeViewer(
      env=env,
      actor=actor,
      dynamics=dynamics,
      representation=representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=cfg.num_steps_rollout,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task=cfg.initial_task,
    ).run()
  else:
    import viser

    server, port = None, cfg.port
    for candidate in range(cfg.port, cfg.port + 10):
      try:
        server = viser.ViserServer(host=cfg.host, port=candidate, label="supermimic")
        port = candidate
        break
      except OSError:
        continue
    if server is None:
      raise RuntimeError(f"No free port in {cfg.port}..{cfg.port + 9}")
    print(f"[INFO] Web viewer: http://localhost:{port}", flush=True)
    for url in _lan_urls(port):
      print(f"[INFO] Web viewer (LAN): {url}", flush=True)
    SuperMimicViserViewer(
      env=env,
      actor=actor,
      dynamics=dynamics,
      representation=representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=cfg.num_steps_rollout,
      motion_names=motion_names,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task=cfg.initial_task,
      viser_server=server,
    ).run()

  env.close()


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(PlayConfig, args=remaining_args, config=mjlab.TYRO_FLAGS)
  play(chosen_task, args)


if __name__ == "__main__":
  main()
