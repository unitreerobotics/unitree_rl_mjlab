# SuperMimic x H2X. Builds on SuperMimic (github.com/HybridRobotics/supermimic)
# and mjlab (github.com/mujocolab/mjlab), both Apache-2.0.
"""Tests for the paper-reproduction options: LR schedule, optimizer choice."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from supermimic.learners.learner_utils import build_optimizers
from supermimic.runners.supermimic_runner import cosine_lr_factor


def test_cosine_lr_factor_endpoints_and_hold():
  assert cosine_lr_factor(0, 250_000, 0.03) == pytest.approx(1.0)
  assert cosine_lr_factor(125_000, 250_000, 0.03) == pytest.approx(0.515)
  assert cosine_lr_factor(250_000, 250_000, 0.03) == pytest.approx(0.03)
  assert cosine_lr_factor(320_000, 250_000, 0.03) == pytest.approx(0.03)
  factors = [cosine_lr_factor(i, 100, 0.03) for i in range(0, 101, 10)]
  assert all(a >= b for a, b in zip(factors, factors[1:], strict=False))
  assert cosine_lr_factor(50, 100, 0.0) == pytest.approx(
    0.5 * (1 + math.cos(0.5 * math.pi))
  )


def _mlp() -> nn.Module:
  return nn.Sequential(
    nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 8), nn.ELU(), nn.Linear(8, 2)
  )


def test_build_optimizers_muon_flag():
  muon = build_optimizers([_mlp()], 1e-3, muon=True)
  assert [type(o).__name__ for o in muon] == ["Adam", "Muon"]
  adam = build_optimizers([_mlp()], 1e-3, muon=False)
  assert len(adam) == 1 and isinstance(adam[0], torch.optim.Adam)
  # Adam's lr is a tensor the schedule can change in place.
  group = adam[0].param_groups[0]
  assert torch.is_tensor(group["lr"])
  group["lr"].fill_(5e-4)
  assert float(adam[0].param_groups[0]["lr"]) == pytest.approx(5e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA graphs")
def test_lr_change_reaches_captured_update():
  """An in-place lr change must reach a CUDA-graph-captured Adam step."""
  from tensordict import TensorDict

  from supermimic.learners.learner_utils import (
    CapturedUpdate,
    _optimize_step,
    graph_state,
  )

  device = "cuda"
  model = _mlp().to(device)
  optimizers = build_optimizers([model], 1e-2, device=device, muon=False)

  def update(batch: TensorDict) -> dict[str, torch.Tensor]:
    loss = model(batch["x"]).square().mean()
    _optimize_step(optimizers, loss, list(model.parameters()), max_norm=1.0)
    return {"loss": loss.detach()}

  captured = CapturedUpdate(update, lambda: graph_state([model], optimizers))
  batch = TensorDict({"x": torch.randn(64, 4, device=device)}, batch_size=[64])
  for _ in range(5):  # warmup, capture, replay
    captured(batch)
  assert captured._graph is not None
  lr = optimizers[0].param_groups[0]["lr"]

  def step_delta() -> float:
    before = [p.detach().clone() for p in model.parameters()]
    captured(batch)
    return sum(
      (p - b).abs().sum().item()
      for p, b in zip(model.parameters(), before, strict=True)
    )

  lr.fill_(0.0)
  assert step_delta() == 0.0
  lr.fill_(1e-2)
  big = step_delta()
  lr.fill_(1e-4)
  small = step_delta()
  assert big > 0.0 and 20 < big / small < 500
