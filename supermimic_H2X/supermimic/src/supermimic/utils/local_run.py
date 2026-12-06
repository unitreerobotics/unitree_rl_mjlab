# Modified for SuperMimic x H2X (see the top-level README). Original: github.com/HybridRobotics/supermimic, Apache-2.0.
"""Local run directories: the serialized run config and versioned checkpoints.

A training run writes everything under ``logs/<task_id>/<timestamp>[_<run_name>]``::

  run_config.json            task id, motion file(s), env and runner cfg
  events.out.tfevents.*      TensorBoard scalars
  checkpoints/model_<step>/  world_model.pt, actor.pt[, critic.pt, *.onnx]
"""

from __future__ import annotations

import glob
import json
import os
import shutil
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

RUN_CONFIG_FILE = "run_config.json"
CHECKPOINT_DIR = "checkpoints"
WORLD_MODEL_FILE = "world_model.pt"
_PREFIX = "model_"


def save_run_config(run_dir: Path, **config: Any) -> Path:
  """Write ``config`` to ``run_dir/run_config.json``.

  Dataclass values become dicts; values JSON can't hold (callables, classes)
  are stored as their ``repr``.
  """
  data = {
    key: asdict(value) if is_dataclass(value) and not isinstance(value, type) else value
    for key, value in config.items()
  }
  path = run_dir / RUN_CONFIG_FILE
  path.write_text(json.dumps(data, indent=2, default=repr))
  return path


def load_run_config(run_dir: Path) -> dict[str, Any]:
  """The dict ``save_run_config`` wrote for ``run_dir``."""
  path = run_dir / RUN_CONFIG_FILE
  if not path.is_file():
    raise FileNotFoundError(f"{path} not found; {run_dir} is not a training run")
  return json.loads(path.read_text())


def _step(path: Path) -> int:
  return int(path.name[len(_PREFIX) :])


def checkpoint_dirs(run_dir: Path) -> list[Path]:
  """The run's checkpoint directories, oldest step first."""
  root = run_dir / CHECKPOINT_DIR
  if not root.is_dir():
    return []
  found = [
    p
    for p in root.iterdir()
    if p.is_dir() and p.name.startswith(_PREFIX) and p.name[len(_PREFIX) :].isdigit()
  ]
  return sorted(found, key=_step)


def new_checkpoint_dir(run_dir: Path, step: int) -> Path:
  """Create an empty staging directory for ``step``'s checkpoint files.

  ``commit_checkpoint`` renames it into place, so an interrupted save never
  leaves a half-written checkpoint that ``resolve_checkpoint`` would pick.
  """
  path = run_dir / CHECKPOINT_DIR / f"{_PREFIX}{step:08d}.tmp"
  shutil.rmtree(path, ignore_errors=True)
  path.mkdir(parents=True)
  return path


def commit_checkpoint(staging: Path) -> Path:
  """Move a ``new_checkpoint_dir`` staging directory to its final name."""
  final = staging.with_suffix("")
  if final.exists():
    shutil.rmtree(final)
  staging.rename(final)
  return final


def prune_checkpoints(run_dir: Path, keep_last: int, milestone_steps: int) -> None:
  """Delete old checkpoints, keeping the newest ``keep_last`` and every one
  whose step is a multiple of ``milestone_steps``."""
  dirs = checkpoint_dirs(run_dir)
  stale = dirs[:-keep_last] if keep_last > 0 else dirs
  for path in stale:
    if milestone_steps > 0 and _step(path) % milestone_steps == 0:
      continue
    shutil.rmtree(path)


def resolve_checkpoint(path: str | Path) -> tuple[Path, Path]:
  """``(run_dir, checkpoint_dir)`` for ``path``.

  ``path`` may be a checkpoint directory (or a file inside one), a run
  directory (its newest checkpoint) or a task log directory such as
  ``logs/SuperMimic-GenCoord-G1`` (the newest checkpoint of its newest run).
  """
  path = Path(path).expanduser().resolve()
  if path.is_file():
    path = path.parent
  if not path.is_dir():
    raise FileNotFoundError(f"{path} does not exist")

  if (path / WORLD_MODEL_FILE).is_file():
    if (path / RUN_CONFIG_FILE).is_file():
      run_dir = path  # standalone model folder: checkpoint files + run config
    elif path.parent.name == CHECKPOINT_DIR:
      run_dir = path.parent.parent
    else:
      run_dir = path.parent
    load_run_config(run_dir)  # fail early when the run config is missing
    return run_dir, path

  if not (path / RUN_CONFIG_FILE).is_file():
    runs = sorted(
      (p for p in path.iterdir() if (p / RUN_CONFIG_FILE).is_file()),
      key=lambda p: p.name,
    )
    if not runs:
      raise FileNotFoundError(f"no training run or checkpoint found in {path}")
    path = runs[-1]

  dirs = checkpoint_dirs(path)
  if not dirs:
    raise FileNotFoundError(f"run {path} has no checkpoints")
  return path, dirs[-1]


def expand_motion_source(source: str | list[str]) -> list[str]:
  """Motion file paths of ``source``: a comma-separated string or a list, whose
  entries may contain ``~`` and globs (matched in sorted order)."""
  entries = (
    [p.strip() for p in source.split(",")] if isinstance(source, str) else source
  )
  files: list[str] = []
  for entry in entries:
    expanded = os.path.expanduser(entry)
    if any(c in expanded for c in "*?[]"):
      files += sorted(glob.glob(expanded))
    else:
      files.append(expanded)
  if not files:
    raise ValueError(f"No motion files matched: {source}")
  return files
