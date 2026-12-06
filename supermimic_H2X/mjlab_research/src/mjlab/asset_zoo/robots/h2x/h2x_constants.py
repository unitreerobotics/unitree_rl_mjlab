# SuperMimic x H2X. Builds on SuperMimic (github.com/HybridRobotics/supermimic)
# and mjlab (github.com/mujocolab/mjlab), both Apache-2.0.
"""H2X robot constants.

Model: ``assets/h2x.xml``. Actuators: MuJoCo built-in position actuators with the
PD gains, effort limits and armature listed in ``assets/actuators.json``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

H2X_ASSETS: Path = MJLAB_SRC_PATH / "asset_zoo" / "robots" / "h2x" / "assets"
H2X_XML: Path = H2X_ASSETS / "h2x.xml"
H2X_ACTUATORS_JSON: Path = H2X_ASSETS / "actuators.json"
assert H2X_XML.exists(), H2X_XML
assert H2X_ACTUATORS_JSON.exists(), H2X_ACTUATORS_JSON


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(H2X_XML))


##
# Joint names.
##

# Model joint order: 12 legs, 3 waist, 2 head, 14 arms.
DOF_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "head_pitch_joint",
  "head_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
# The policy commands 23 joints; head and wrists follow the reference motion.
HELD_DOF_NAMES: tuple[str, ...] = tuple(
  j for j in DOF_NAMES if "_wrist_" in j or j.startswith("head_")
)
CTRL_DOF_NAMES: tuple[str, ...] = tuple(j for j in DOF_NAMES if j not in HELD_DOF_NAMES)
assert len(CTRL_DOF_NAMES) == 23, len(CTRL_DOF_NAMES)

# Bodies scored by the tracking reward (including the wrist ends, so the held
# joints are tracked too).
KEY_BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)

##
# Actuators: one built-in position actuator group per motor group.
##

_actuator_table: dict = json.loads(H2X_ACTUATORS_JSON.read_text())
_GROUP_JOINTS: dict[str, tuple[str, ...]] = {
  group: tuple(
    j for j in DOF_NAMES if any(re.fullmatch(e, j) for e in params["joint_names_expr"])
  )
  for group, params in _actuator_table["groups"].items()
}
# Every joint is matched by exactly one group.
assert sorted(j for js in _GROUP_JOINTS.values() for j in js) == sorted(DOF_NAMES)

# Joint-side losses: dry friction = 3% of the motor's peak torque Y1; viscous
# damping = 30% of Y1 at the corner speed X1, capped at 3 N·m·s/rad. Without them
# the simulated joints are lossless and policies learn fast corrections that make
# the real robot shake.
FRICTION_TORQUE_RATIO = 0.03
VISCOUS_TORQUE_RATIO = 0.3
VISCOUS_DAMPING_MAX = 3.0

H2X_ACTUATORS: tuple[BuiltinPositionActuatorCfg, ...] = tuple(
  BuiltinPositionActuatorCfg(
    target_names_expr=_GROUP_JOINTS[group],
    stiffness=params["stiffness"],
    damping=params["damping"],
    effort_limit=params["effort_limit_sim"],
    armature=params["armature"],
    frictionloss=FRICTION_TORQUE_RATIO * params["Y1"],
    viscous_damping=min(
      VISCOUS_TORQUE_RATIO * params["Y1"] / params["X1"], VISCOUS_DAMPING_MAX
    ),
  )
  for group, params in _actuator_table["groups"].items()
)

##
# Keyframes.
##

# Default standing pose.
DEFAULT_JOINT_POS: dict[str, float] = {
  ".*_hip_pitch_joint": -0.2,
  ".*_knee_joint": 0.4,
  ".*_ankle_pitch_joint": -0.2,
  ".*_shoulder_pitch_joint": 0.14,
  "left_shoulder_roll_joint": 0.25,
  "right_shoulder_roll_joint": -0.25,
  ".*_elbow_joint": 1.0,
}

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.95),
  joint_pos=DEFAULT_JOINT_POS,
  joint_vel={".*": 0.0},
)

##
# Collisions: robot vs. ground only (no self-collision), every collision geom
# one group so the foot-friction randomisation gives one value per env.
##

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.8,),
  # 2 x physics dt: the stiffest MuJoCo allows at 200 Hz.
  solref=(0.01, 1.0),
)

##
# Robot config and action scale.
##


def get_h2x_robot_cfg() -> EntityCfg:
  """Get a fresh H2X robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=H2X_ACTUATORS,
      soft_joint_pos_limit_factor=0.9,
    ),
  )


# Same convention as G1: the policy action moves the joint target a quarter of
# the torque range away from the default pose (0.25 * effort_limit / stiffness).
H2X_ACTION_SCALE: dict[str, float] = {
  name: 0.25 * params["effort_limit_sim"] / params["stiffness"]
  for group, params in _actuator_table["groups"].items()
  for name in _GROUP_JOINTS[group]
}
