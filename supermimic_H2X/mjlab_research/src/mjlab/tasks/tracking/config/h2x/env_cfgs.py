# SuperMimic x H2X. Builds on SuperMimic (github.com/HybridRobotics/supermimic)
# and mjlab (github.com/mujocolab/mjlab), both Apache-2.0.
"""H2X flat tracking environment configuration.

Wired like the G1 tracking config, with the H2X specifics: its actuators, 23
policy joints (head and wrists follow the reference motion), robot-vs-ground
contacts only, and larger contact and constraint buffers (the robot has more DOF
than the G1).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.asset_zoo.robots import H2X_ACTION_SCALE, get_h2x_robot_cfg
from mjlab.asset_zoo.robots.h2x.h2x_constants import (
  CTRL_DOF_NAMES,
  HELD_DOF_NAMES,
  KEY_BODY_NAMES,
)
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg


@dataclass(kw_only=True)
class H2xJointPositionActionCfg(JointPositionActionCfg):
  """Position action whose held joints follow the reference motion."""

  held_joint_names: tuple[str, ...] = HELD_DOF_NAMES
  command_name: str = "motion"

  def build(self, env: ManagerBasedRlEnv) -> "H2xJointPositionAction":
    return H2xJointPositionAction(self, env)


class H2xJointPositionAction(JointPositionAction):
  cfg: H2xJointPositionActionCfg

  def __init__(self, cfg: H2xJointPositionActionCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg=cfg, env=env)
    ids, names = self._entity.find_joints(cfg.held_joint_names, preserve_order=True)
    assert tuple(names) == tuple(cfg.held_joint_names), names
    self._held_ids = torch.tensor(ids, device=self.device, dtype=torch.long)

  def apply_actions(self) -> None:
    """Write the policy's 23 targets, then the reference angles for the held 8."""
    super().apply_actions()
    command: MotionCommand = self._env.command_manager.get_term(self.cfg.command_name)
    self._entity.set_joint_position_target(
      command.joint_pos[:, self._held_ids], joint_ids=self._held_ids
    )


def h2x_flat_tracking_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the H2X flat terrain tracking configuration."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_h2x_robot_cfg()}
  # Robot vs. ground only: no self-collision sensor, matching the robot's
  # contact setup (contype 0 on every robot geom).
  cfg.scene.sensors = ()

  # The policy commands the 23 CTRL joints; head and wrists follow the
  # reference motion.
  cfg.actions = {
    "joint_pos": H2xJointPositionActionCfg(
      entity_name="robot",
      actuator_names=CTRL_DOF_NAMES,
      preserve_order=True,
      scale={j: H2X_ACTION_SCALE[j] for j in CTRL_DOF_NAMES},
      use_default_offset=True,
    )
  }

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "pelvis"
  motion_cmd.body_names = KEY_BODY_NAMES

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = r".*_collision$"
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
  )

  cfg.viewer.body_name = "torso_link"

  # H2X has 31 actuated DOF and three contact-dimension-3 feet per side.
  cfg.sim.nconmax = 64
  cfg.sim.njmax = 350
  # 20 linesearch iterations ran out on ~2% of H2X env steps; 30 is cheap.
  cfg.sim.mujoco.ls_iterations = 30

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg
