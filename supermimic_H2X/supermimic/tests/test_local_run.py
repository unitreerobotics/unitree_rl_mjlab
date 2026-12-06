# SuperMimic x H2X. Builds on SuperMimic (github.com/HybridRobotics/supermimic)
# and mjlab (github.com/mujocolab/mjlab), both Apache-2.0.
"""Tests for local run directories: run config and checkpoint management."""

from __future__ import annotations

from pathlib import Path

import pytest

from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.utils.local_run import (
  checkpoint_dirs,
  commit_checkpoint,
  expand_motion_source,
  load_run_config,
  new_checkpoint_dir,
  prune_checkpoints,
  resolve_checkpoint,
  save_run_config,
)


def _make_run(root: Path, name: str, steps: list[int]) -> Path:
  run_dir = root / name
  run_dir.mkdir(parents=True)
  save_run_config(run_dir, task_id="Task", motion_file="/m.npz", fn=len)
  for step in steps:
    staging = new_checkpoint_dir(run_dir, step)
    (staging / "world_model.pt").touch()
    commit_checkpoint(staging)
  return run_dir


def test_run_config_roundtrip(tmp_path):
  cfg = SuperMimicRunnerCfg(latent_dim=7)
  save_run_config(tmp_path, task_id="Task", runner_cfg=cfg, fn=len)
  loaded = load_run_config(tmp_path)
  assert loaded["task_id"] == "Task"
  assert isinstance(loaded["fn"], str)  # non-JSON values fall back to repr
  assert load_runner_cfg(loaded) == cfg


def test_prune_keeps_newest_and_milestones(tmp_path):
  run_dir = _make_run(tmp_path, "run", [0, 10, 20, 30, 40, 50])
  prune_checkpoints(run_dir, keep_last=2, milestone_steps=20)
  steps = [int(p.name.split("_")[1]) for p in checkpoint_dirs(run_dir)]
  assert steps == [0, 20, 40, 50]


def test_resolve_checkpoint_variants(tmp_path):
  old = _make_run(tmp_path, "2026-01-01_00-00-00", [0, 100])
  new = _make_run(tmp_path, "2026-01-02_00-00-00_b", [0, 5])
  latest_new = new / "checkpoints" / "model_00000005"
  assert resolve_checkpoint(tmp_path) == (new, latest_new)
  assert resolve_checkpoint(old) == (old, old / "checkpoints" / "model_00000100")
  first = old / "checkpoints" / "model_00000000"
  assert resolve_checkpoint(first) == (old, first)
  assert resolve_checkpoint(first / "world_model.pt") == (old, first)


def test_uncommitted_checkpoint_is_ignored(tmp_path):
  run_dir = _make_run(tmp_path, "run", [0])
  (new_checkpoint_dir(run_dir, 10) / "world_model.pt").touch()  # never committed
  assert resolve_checkpoint(run_dir)[1].name == "model_00000000"


def test_resolve_checkpoint_errors(tmp_path):
  with pytest.raises(FileNotFoundError):
    resolve_checkpoint(tmp_path / "missing")
  with pytest.raises(FileNotFoundError):
    resolve_checkpoint(_make_run(tmp_path, "empty", []))


def test_expand_motion_source(tmp_path):
  for name in ("b.npz", "a.npz"):
    (tmp_path / name).touch()
  assert expand_motion_source(str(tmp_path / "*.npz")) == [
    str(tmp_path / "a.npz"),
    str(tmp_path / "b.npz"),
  ]
  assert expand_motion_source("x.npz, y.npz") == ["x.npz", "y.npz"]
  with pytest.raises(ValueError):
    expand_motion_source(str(tmp_path / "*.csv"))
