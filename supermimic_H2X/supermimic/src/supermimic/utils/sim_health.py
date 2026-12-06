# SuperMimic x H2X. Builds on SuperMimic (github.com/HybridRobotics/supermimic)
# and mjlab (github.com/mujocolab/mjlab), both Apache-2.0.
"""MuJoCo Warp simulation health: solver-limit and buffer-overflow rates.

MuJoCo Warp ORs an ``OverflowType`` flag into ``data.overflow[world]`` whenever
a world hits the solver or linesearch iteration limit or overflows a contact or
constraint buffer, and never clears it. ``SimHealthMonitor`` reads the flags
after every env step (one env step covers ``decimation`` physics steps), counts
the share of worlds that raised each group, and clears them. No MuJoCo Warp
kernel reads the flags, so clearing them does not change the simulation.
"""

from __future__ import annotations

import mujoco_warp as mjw
import torch
import warp as wp

_O = mjw.OverflowType
OVERFLOW_GROUPS: dict[str, int] = {
  "Sim/solver_iteration_limit_rate": int(_O.ITERATIONS),
  "Sim/linesearch_limit_rate": int(_O.LS_ITERATIONS),
  "Sim/contact_overflow_rate": int(_O.BROADPHASE | _O.NARROWPHASE),
  "Sim/constraint_overflow_rate": int(_O.NEFC | _O.NJMAX_NNZ),
  "Sim/other_overflow_rate": int(
    _O.CCD | _O.HFIELD | _O.CONTACT_MATCH | _O.NVMAX | _O.EPA_HORIZON | _O.TACTILE
  ),
}
_SOLVER_LIMITS = int(_O.ITERATIONS | _O.LS_ITERATIONS)


def quiet_solver_limit_warnings(sim) -> None:
  """Stop printing the solver and linesearch iteration-limit warnings.

  Their flags are still set (and counted by ``SimHealthMonitor``); capacity
  overflows (contacts, constraints, CCD) keep printing. The option is baked into
  kernels when they are recorded, so the simulation graphs are re-captured.
  """
  opt = sim.wp_model.opt
  opt.warn_overflow = int(opt.warn_overflow) & ~_SOLVER_LIMITS
  sim.create_graph()


class SimHealthMonitor:
  """Per-env-step overflow rates and peak buffer use of one ``Simulation``."""

  def __init__(self, sim) -> None:
    self._data = sim.wp_data
    self._overflow = wp.to_torch(self._data.overflow)
    self._nacon = wp.to_torch(self._data.nacon)
    self._nefc = wp.to_torch(self._data.nefc)
    device = self._overflow.device
    self._masks = torch.tensor(
      list(OVERFLOW_GROUPS.values()), dtype=self._overflow.dtype, device=device
    )
    self._hits = torch.zeros(len(OVERFLOW_GROUPS), device=device)
    self._peak_nacon = torch.zeros((), device=device)
    self._peak_nefc = torch.zeros((), device=device)
    self._steps = 0

  def record(self) -> None:
    """Fold the flags raised since the last call into the counts; on device."""
    bits = self._overflow
    self._hits += ((bits.unsqueeze(-1) & self._masks) != 0).float().mean(dim=0)
    bits.zero_()
    # In place: record() runs under torch.inference_mode().
    torch.maximum(self._peak_nacon, self._nacon[0].float(), out=self._peak_nacon)
    torch.maximum(self._peak_nefc, self._nefc.max().float(), out=self._peak_nefc)
    self._steps += 1

  def stats(self) -> dict[str, float]:
    """Rates and peak utilizations since the last call, then reset."""
    if self._steps == 0:
      return {}
    rates = (self._hits / self._steps).tolist()
    out = dict(zip(OVERFLOW_GROUPS, rates, strict=True))
    out["Sim/contact_peak_utilization"] = self._peak_nacon.item() / max(
      self._data.naconmax, 1
    )
    out["Sim/constraint_peak_utilization"] = self._peak_nefc.item() / max(
      self._data.njmax, 1
    )
    self._hits.zero_()
    self._peak_nacon.zero_()
    self._peak_nefc.zero_()
    self._steps = 0
    return out
