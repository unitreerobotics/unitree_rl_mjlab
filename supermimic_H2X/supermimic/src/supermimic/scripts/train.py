# Modified for SuperMimic x H2X (see the top-level README). Original: github.com/HybridRobotics/supermimic, Apache-2.0.
"""Script to train World Model using SuperMimicRunner."""

from __future__ import annotations

import signal
from dataclasses import dataclass

import mjlab.tasks  # noqa: F401
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import (
  create_env,
  resolve_motion_arg,
  setup_device,
)


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  motion_file: str | None = None
  """Motion ``.npz`` file(s): a path, a glob or comma-separated paths."""

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    return TrainConfig(
      env=env_cfg,
      runner=SuperMimicRunnerCfg(),
    )


def main() -> None:
  # Parse first argument to choose the task.
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  device = setup_device(args.device)
  print(f"[INFO] Loading environment: {chosen_task}")

  if not args.motion_file:
    raise SystemExit("--motion-file is required (a converted motion .npz)")
  motion_file = resolve_motion_arg(args.motion_file)
  args.env.commands["motion"].motion_file = motion_file
  print(f"[INFO] Using motion file: {motion_file}")

  # Auto-detect representation from task_id if not explicitly set
  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")

  args.env.commands["motion"].sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )
  args.env.commands["motion"].bin_duration_s = args.runner.reset_bin_duration_s

  env = create_env(args.env, args.num_envs, device)

  # Init Runner
  runner = SuperMimicRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    motion_file=motion_file,
    device=device,
  )

  runner.run()
  # A terminal Ctrl+C reaches the process twice (directly and via `uv run`); the
  # late copy must not interrupt torch's compile-worker shutdown at exit.
  signal.signal(signal.SIGINT, signal.SIG_IGN)


if __name__ == "__main__":
  main()
