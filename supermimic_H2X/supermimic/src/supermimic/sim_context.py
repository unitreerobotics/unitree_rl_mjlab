# Modified for SuperMimic x H2X (see the top-level README). Original: github.com/HybridRobotics/supermimic, Apache-2.0.
"""Per-env sim-context conditioning for the world model."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEGENERATE_HALF_WIDTH = 1e-3
"""Half-widths at or below this are treated as constant. Float32 ULP for
O(1) values is ~1e-7; dividing ``(raw - mean)`` by ``half_width`` amplifies
that noise by ``1/half_width``. At 1e-3 the worst-case amplified noise is
~1e-4 — well below the [-1, 1] signal range. Below ~1e-6 the noise
overwhelms the signal entirely. All default DR ranges
(foot_friction ±0.45, base_com ±0.025–0.05, encoder_bias ±0.01) clear
this threshold."""


def _mean_scale(lo: float, hi: float) -> tuple[float, float]:
  """Range → (mean, scale). Half-widths below the precision floor get
  scale=1.0 so ``(raw - mean) ≈ 0`` instead of amplifying float-ULP noise."""
  assert hi >= lo, f"empty range: lo={lo}, hi={hi}"
  half = (hi - lo) / 2.0
  return (lo + hi) / 2.0, half if half > _DEGENERATE_HALF_WIDTH else 1.0


_ENTITY_IDS_ATTR = {"body": "body_ids", "site": "site_ids", "geom": "geom_ids"}


class SimContextSpec(ABC):
  name: str
  dim: int

  @abstractmethod
  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    """Resolve indices and ``dim``; return each column's DR range ``(lo, hi)``."""
    ...

  @abstractmethod
  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return raw per-env values of shape ``(num_envs, dim)``."""
    ...

  @staticmethod
  def _global_entity_id(asset, entity_type: str, local_idx: int) -> int:
    """Asset-local entity index → mjModel global index. DR writes at global
    ids; reading at asset-local silently returns an unrandomized neighbor."""
    return int(getattr(asset.indexing, _ENTITY_IDS_ATTR[entity_type])[local_idx].item())


def _offset_ranges(
  default: torch.Tensor, ranges: list[tuple[float, float]], operation: str
) -> list[tuple[float, float]]:
  """Event delta ranges -> ranges of the absolute model values the spec reads."""
  if operation == "abs":
    return ranges
  out = []
  for d, (lo, hi) in zip(default.reshape(-1).tolist(), ranges, strict=True):
    lo, hi = (d + lo, d + hi) if operation == "add" else (d * lo, d * hi)
    out.append((min(lo, hi), max(lo, hi)))
  return out


class FootFrictionSpec(SimContextSpec):
  """Per-env tangential foot friction read from one matching geom.

  mjlab's ``foot_friction`` event uses ``shared_random=True``, so all matching
  geoms in one env carry the same value; we read from the first match.
  """

  name = "foot_friction"
  dim = 1

  def __init__(self) -> None:
    self._geom_idx: int | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"FootFrictionSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    ranges = params["ranges"]

    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    pattern = asset_cfg.geom_names
    if isinstance(pattern, str):
      pat = re.compile(pattern)
      matches = [i for i, name in enumerate(asset.geom_names) if pat.match(name)]
    elif isinstance(pattern, (list, tuple)) and pattern:
      name_set = set(pattern)
      matches = [i for i, name in enumerate(asset.geom_names) if name in name_set]
    else:
      raise ValueError(f"FootFrictionSpec: '{self.name}' has empty geom_names")
    if not matches:
      raise ValueError(
        f"FootFrictionSpec: no geoms in '{asset_cfg.name}' match {pattern!r}"
      )
    self._geom_idx = self._global_entity_id(asset, "geom", matches[0])
    return [ranges[0] if isinstance(ranges, dict) else ranges]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._geom_idx is None:
      raise RuntimeError("FootFrictionSpec.read() called before bind()")
    return env.sim.model.geom_friction[:, self._geom_idx : self._geom_idx + 1, 0]


class CoMOffsetSpec(SimContextSpec):
  name = "base_com"
  dim = 3

  def __init__(self) -> None:
    self._body_id: int | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"CoMOffsetSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    ranges = params["ranges"]
    asset_cfg = params["asset_cfg"]
    if len(asset_cfg.body_names) != 1:
      raise ValueError(
        f"CoMOffsetSpec: expected exactly 1 body_name, got {asset_cfg.body_names!r}"
      )
    body_name = asset_cfg.body_names[0]
    asset = env.scene[asset_cfg.name]
    self._body_id = self._global_entity_id(
      asset, "body", asset.body_names.index(body_name)
    )
    delta = [ranges[i] for i in range(self.dim)]
    get_default = getattr(getattr(env, "sim", None), "get_default_field", None)
    if get_default is None:  # lightweight test doubles without a compiled model
      return delta
    default = get_default("body_ipos")[self._body_id]
    return _offset_ranges(
      default, [ranges[i] for i in range(self.dim)], params.get("operation", "add")
    )

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._body_id is None:
      raise RuntimeError("CoMOffsetSpec.read() called before bind()")
    return env.sim.model.body_ipos[:, self._body_id, :]


class EncoderBiasSpec(SimContextSpec):
  name = "encoder_bias"
  dim = 0  # set in bind() from asset.num_joints

  def __init__(self) -> None:
    self._asset_name: str | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"EncoderBiasSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    self._asset_name = asset_cfg.name
    self.dim = env.scene[self._asset_name].num_joints
    return [params["bias_range"]] * self.dim

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._asset_name is None:
      raise RuntimeError("EncoderBiasSpec.read() called before bind()")
    return env.scene[self._asset_name].data.encoder_bias


class _BodyFieldSpec(SimContextSpec):
  """Per-env model field of the bodies an event randomizes, one column per
  (body, axis). ``field`` is ``body_mass`` (scalar) or ``body_ipos`` (xyz)."""

  name = ""
  field = ""

  def __init__(self) -> None:
    self._body_ids: list[int] = []
    self._axes: list[int] = []

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"{type(self).__name__}: no event '{self.name}'")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    local_ids, _ = asset.find_bodies(asset_cfg.body_names, preserve_order=True)
    if not local_ids:
      raise ValueError(f"{type(self).__name__}: no bodies match {asset_cfg.body_names}")
    self._body_ids = [self._global_entity_id(asset, "body", i) for i in local_ids]
    ranges = params["ranges"]
    if isinstance(ranges, dict):
      self._axes = sorted(ranges)
      per_body = [ranges[a] for a in self._axes]
    else:
      self._axes = []
      per_body = [ranges]
    self.dim = len(self._body_ids) * len(per_body)
    default = env.sim.get_default_field(self.field)[self._body_ids]
    if self._axes:
      default = default[..., self._axes]
    return _offset_ranges(
      default, per_body * len(self._body_ids), params.get("operation", "scale")
    )

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if not self._body_ids:
      raise RuntimeError(f"{type(self).__name__}.read() called before bind()")
    values = getattr(env.sim.model, self.field)[:, self._body_ids]
    if self._axes:
      values = values[..., self._axes]
    return values.reshape(values.shape[0], -1)


class BaseMassSpec(_BodyFieldSpec):
  name = "base_mass"
  field = "body_mass"


class HandMassSpec(_BodyFieldSpec):
  name = "hand_mass"
  field = "body_mass"


class HandCoMSpec(_BodyFieldSpec):
  name = "hand_com"
  field = "body_ipos"


class _ScaledFieldSpec(SimContextSpec):
  """Per-env model field an event randomizes with ``operation="scale"``, one
  column per dof (``entity="dof"``) or actuator ctrl (``entity="actuator"``).

  Column ranges are the default (compiled) value times the event's scale range;
  ``sign`` flips fields stored negated (``biasprm`` holds ``-kp``, ``-kd``).
  """

  name = ""
  field = ""
  entity = "dof"
  index: int | None = None
  sign = 1.0
  range_key = "ranges"

  def __init__(self) -> None:
    self._ids: torch.Tensor | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"{type(self).__name__}: no event '{self.name}'")
    params = event_cfg.params
    assert params.get("operation", "scale") == "scale", params.get("operation")
    asset_cfg = params["asset_cfg"]
    asset_cfg.resolve(env.scene)
    indexing = env.scene[asset_cfg.name].indexing
    if self.entity == "dof":
      ids = indexing.joint_v_adr[asset_cfg.joint_ids]
    else:
      ids = indexing.ctrl_ids[asset_cfg.actuator_ids]
    self._ids = torch.as_tensor(ids, device=env.device).reshape(-1)
    self.dim = int(self._ids.numel())
    default = self._select(env.sim.get_default_field(self.field)[None])[0] * self.sign
    lo, hi = params[self.range_key]
    return [
      tuple(sorted((float(d) * lo, float(d) * hi))) for d in default.detach().cpu()
    ]

  def _select(self, values: torch.Tensor) -> torch.Tensor:
    assert self._ids is not None
    values = values[:, self._ids]
    return values if self.index is None else values[..., self.index]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._ids is None:
      raise RuntimeError(f"{type(self).__name__}.read() called before bind()")
    return self._select(getattr(env.sim.model, self.field)) * self.sign


class JointFrictionSpec(_ScaledFieldSpec):
  name = "joint_friction"
  field = "dof_frictionloss"


class JointDampingSpec(_ScaledFieldSpec):
  name = "joint_damping"
  field = "dof_damping"


class JointArmatureSpec(_ScaledFieldSpec):
  name = "joint_armature"
  field = "dof_armature"


class ActuatorKpSpec(_ScaledFieldSpec):
  """PD stiffness of position actuators (``gainprm[0]``)."""

  name = "pd_gains"
  field = "actuator_gainprm"
  entity = "actuator"
  index = 0
  range_key = "kp_range"


class ActuatorKdSpec(_ScaledFieldSpec):
  """PD damping of position actuators (``biasprm[2] = -kd``)."""

  name = "pd_gains"
  field = "actuator_biasprm"
  entity = "actuator"
  index = 2
  sign = -1.0
  range_key = "kd_range"


class SimContext(nn.Module):
  def __init__(self, specs: list[SimContextSpec], ranges: list[tuple[float, float]]):
    super().__init__()
    self.specs = list(specs)
    stats = [_mean_scale(lo, hi) for lo, hi in ranges]
    self.register_buffer("mean", torch.tensor([m for m, _ in stats]))
    self.register_buffer("scale", torch.tensor([s for _, s in stats]))

  @classmethod
  def from_env(cls, env: ManagerBasedRlEnv) -> SimContext:
    """Discover, build, bind, and validate from the env's active DR events.

    Spec order here is the column layout of the normalized context: the replay
    buffer's ``sim_ctx`` field and the Dynamics input.
    """
    candidates: tuple[type[SimContextSpec], ...] = (
      FootFrictionSpec,
      CoMOffsetSpec,
      EncoderBiasSpec,
      BaseMassSpec,
      HandMassSpec,
      HandCoMSpec,
      JointFrictionSpec,
      JointDampingSpec,
      JointArmatureSpec,
      ActuatorKpSpec,
      ActuatorKdSpec,
    )
    specs = [c() for c in candidates if c.name in env.cfg.events]
    if not specs:
      raise RuntimeError(
        "No sim_ctx specs derived from env.cfg.events. "
        "Enable at least one DR event (foot_friction, base_com, encoder_bias) "
        "in the task cfg."
      )
    return cls(specs, [r for s in specs for r in s.bind(env)]).to(env.device)

  @property
  def output_dim(self) -> int:
    return sum(spec.dim for spec in self.specs)

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Normalized per-env context ``(num_envs, output_dim)``, in spec order."""
    return (torch.cat([s.read(env) for s in self.specs], -1) - self.mean) / self.scale

  def find(self, name: str) -> slice | None:
    """The columns spec ``name`` occupies in a normalized context."""
    offset = 0
    for spec in self.specs:
      if spec.name == name:
        return slice(offset, offset + spec.dim)
      offset += spec.dim
    return None

  def denormalize(self, sim_ctx: torch.Tensor, columns: slice) -> torch.Tensor:
    """Raw values of ``columns`` in the normalized context ``sim_ctx``."""
    return sim_ctx[..., columns] * self.scale[columns] + self.mean[columns]
