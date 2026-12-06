# SuperMimic x H2X. Builds on SuperMimic (github.com/HybridRobotics/supermimic)
# and mjlab (github.com/mujocolab/mjlab), both Apache-2.0.
"""H2X generalized-coordinate world model environment configuration.

The G1 recipe (``gencoord_env_cfg``: SuperMimic's sensor-actor, full-state and
goal groups, BeyondMimic tracking rewards) on the H2X tracking env cfg from
mjlab, with domain randomisation of the robot's mass properties, contacts,
encoders and actuators. Every randomised physical parameter is per-env and read
into the world model's sim context (``supermimic.sim_context``). No pushes: they are
state jumps the deterministic world model cannot predict.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, nan_detection
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.tracking.config.h2x.env_cfgs import h2x_flat_tracking_env_cfg

from supermimic.tasks.env_cfgs import _apply_gencoord

# Randomisation ranges.
TORSO_COM_RANGES = {0: (-0.08, 0.08), 1: (-0.05, 0.05), 2: (-0.05, 0.05)}  # m
TORSO_MASS_RANGE = (-1.0, 3.0)  # kg added at the torso CoM
HAND_BODIES = ("left_elbow_link", "right_elbow_link")
HAND_MASS_RANGE = (0.0, 1.0)  # kg added at each forearm's CoM
HAND_COM_RANGES = {0: (0.0, 0.05), 1: (-0.01, 0.01), 2: (-0.01, 0.01)}  # m
ENCODER_BIAS_RANGE = (-0.015, 0.015)  # rad
FOOT_FRICTION_RANGE = (0.3, 1.2)
PD_KP_SCALE = (0.9, 1.1)
PD_KD_SCALE = (0.9, 1.1)
JOINT_FRICTION_SCALE = (0.0, 1.5)  # x nominal dry friction (robot cfg)
JOINT_DAMPING_SCALE = (0.0, 1.5)  # x nominal viscous damping
ARMATURE_JOINTS = (
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
)  # parallel-linkage joints
ARMATURE_SCALE = (0.9, 1.5)
ACTION_RATE_WEIGHT = -0.3  # G1 recipe: -0.1


def h2x_gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the H2X generalized-coordinate world model environment."""
  cfg = _apply_gencoord(h2x_flat_tracking_env_cfg(play=play))

  cfg.events["foot_friction"].params["ranges"] = FOOT_FRICTION_RANGE
  cfg.events["base_com"].params["ranges"] = dict(TORSO_COM_RANGES)
  cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
  cfg.events["base_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
      "ranges": TORSO_MASS_RANGE,
      "operation": "add",
    },
  )
  cfg.events["hand_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=HAND_BODIES),
      "ranges": HAND_MASS_RANGE,
      "operation": "add",
    },
  )
  cfg.events["hand_com"] = EventTermCfg(
    mode="startup",
    func=dr.body_com_offset,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=HAND_BODIES),
      "ranges": dict(HAND_COM_RANGES),
      "operation": "add",
    },
  )

  # Actuator / joint losses: redrawn every episode, scaled around the nominal
  # values of the robot cfg.
  robot = SceneEntityCfg("robot")
  cfg.events["pd_gains"] = EventTermCfg(
    mode="reset",
    func=dr.pd_gains,
    params={
      "asset_cfg": robot,
      "kp_range": PD_KP_SCALE,
      "kd_range": PD_KD_SCALE,
      "operation": "scale",
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="reset",
    func=dr.joint_friction,
    params={"asset_cfg": robot, "ranges": JOINT_FRICTION_SCALE, "operation": "scale"},
  )
  cfg.events["joint_damping"] = EventTermCfg(
    mode="reset",
    func=dr.joint_damping,
    params={"asset_cfg": robot, "ranges": JOINT_DAMPING_SCALE, "operation": "scale"},
  )
  cfg.events["joint_armature"] = EventTermCfg(
    mode="startup",
    func=dr.joint_armature,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=ARMATURE_JOINTS),
      "ranges": ARMATURE_SCALE,
      "operation": "scale",
    },
  )

  # Smoother actions (sim and imagined reward share this weight).
  cfg.rewards["action_rate_l2"].weight = ACTION_RATE_WEIGHT

  cfg.terminations["nan_detection"] = TerminationTermCfg(func=nan_detection)
  return cfg
