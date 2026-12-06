# Modified for SuperMimic x H2X (see the top-level README). Original: github.com/HybridRobotics/supermimic, Apache-2.0.
from __future__ import annotations

import math
import signal
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import torch
import tyro
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import StateRepresentation, create_representation
from supermimic.runners.exporter import export_actor_as_onnx
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.sim_context import SimContext
from supermimic.tasks.task_spec import (
  TasksCfg,
  build_actor_obs_td,
  resolve_task_specs,
)
from supermimic.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from supermimic.utils.local_run import (
  WORLD_MODEL_FILE,
  commit_checkpoint,
  new_checkpoint_dir,
  prune_checkpoints,
  resolve_checkpoint,
  save_run_config,
)
from supermimic.utils.logger import Logger
from supermimic.utils.sim_health import SimHealthMonitor, quiet_solver_limit_warnings

# Checkpoints at every MILESTONE_EVERY-th save survive pruning.
MILESTONE_EVERY = 25

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]


@dataclass
class SuperMimicRunnerCfg:
  run_name: str | None = None
  """Suffix of the run directory ``logs/<task>/<timestamp>_<run_name>``."""
  log_root: str = "logs"
  """Root directory for run directories, relative to the working directory."""
  init_wm_checkpoint: str | None = None
  """Warm-start the world model from a local run or checkpoint directory."""
  init_actor_checkpoint: str | None = None
  """Warm-start the actor (weights and normalizers) from a local run or
  checkpoint directory trained with the same robot and observations."""
  actor_freeze_iterations: int = 0
  """Iterations at the start during which the actor's learning rate is 0: the
  world model and critic train on the actor's data before the actor moves."""
  actor_lr_scale: float = 1.0
  """Multiplier on the actor's learning rate (e.g. < 1 when fine-tuning a
  converged actor, whose own run had already decayed its learning rate)."""
  actor_warmup_iterations: int = 0
  """After the freeze, ramp the actor's learning rate linearly from 0 over this
  many iterations, so the first updates of a warm-started actor are small."""
  keep_last_checkpoints: int = 5
  """Newest checkpoints kept on disk; every 25th save is kept as well."""
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  actor_obs: str = "rep_state"  # "rep_state" or "proprio"
  log_interval: int = 10
  save_interval: int = 1000
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)
  max_iterations: int = 1000000
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 1e-1
  """Weight on the latent BC loss pulling non-anchor encoders toward the
  anchor encoder's latent on the same state. 0 disables."""
  tasks: TasksCfg = field(default_factory=TasksCfg)
  """Per-task hyperparameters."""
  slot_mix: dict[str, float] = field(
    default_factory=lambda: {"motion": 1.0, "velocity": 0.0}
  )
  """Fractional slot allocation per task. Must sum to 1.0."""
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticCfg)

  optimizer: Literal["muon", "adam"] = "muon"
  """Optimizer of the world model, actor and critic. 'muon': Muon on hidden
  Linear weights and Adam on the rest (official code). 'adam': Adam on every
  parameter (paper Table A.5); needed by a learning-rate schedule."""
  action_noise_std: float = 0.0
  """Std of the Gaussian noise added to the actor's raw actions while collecting
  in the simulator; the noisy action is executed and stored (paper: 0.1)."""
  lr_schedule: Literal["constant", "cosine"] = "constant"
  """'cosine': decay every learning rate (world model, actor, critic) to
  ``lr_final_ratio`` of its initial value over ``lr_decay_iterations`` training
  iterations, then hold it (paper Table A.5)."""
  lr_decay_iterations: int = 250_000
  lr_final_ratio: float = 0.03
  print_solver_limit_warnings: bool = False
  """Print MuJoCo Warp's per-step solver/linesearch iteration-limit warnings.
  They are counted in TensorBoard (Sim/*) either way; buffer overflows always
  print."""
  reset_bin_duration_s: float = 0.2
  """Width of the reset-sampling bins on the motion timeline (paper: 1 s).
  train.py writes it into the motion command's cfg before env creation."""

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or one of mjlab's native modes.
  train.py resolves this into the motion command's cfg before the env is built
  ('return' drives mjlab's 'external' mode)."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)


@dataclass
class WorldModel:
  """The world model plus the env dimensions that sized it."""

  representation: StateRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  num_goals: int
  num_actions: int

  def bundle(self) -> dict:
    """The ``world_model.pt`` contents."""
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    """Load a ``world_model.pt`` bundle."""
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(
  cfg: SuperMimicRunnerCfg, env: RslRlVecEnvWrapper, device: str
) -> WorldModel:
  """Construct the representation and dynamics for ``env`` sized by ``cfg``.

  Resets ``env`` to read its observation dimensions.
  """
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions

  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  sim_context = SimContext.from_env(env.unwrapped)
  sim_ctx_dim = sim_context.output_dim
  print(
    f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
  )

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)

  representation.bind(env.unwrapped, sim_context)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=num_goals,
    num_actions=num_actions,
  )


def build_actor(
  cfg: SuperMimicRunnerCfg, wm: WorldModel, device: str
) -> MultiEncoderAE:
  """Actor sized by ``cfg``; the resolved task specs live on ``actor.task_specs``."""
  representation = wm.representation
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(wm.num_actions)
  )
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=resolve_task_specs(cfg.tasks, representation, wm.num_goals, device),
    slot_mix=cfg.slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight,
    history_length=cfg.history_length,
  ).to(device)


def load_wm_checkpoint(path: str, wm: WorldModel, device: str) -> None:
  """Warm-start ``wm`` from a local run's (or checkpoint's) world-model bundle."""
  _, checkpoint_dir = resolve_checkpoint(path)
  print(f"[INFO] Loading World Model from {checkpoint_dir}")
  wm.load_bundle(torch.load(checkpoint_dir / WORLD_MODEL_FILE, map_location=device))


def cosine_lr_factor(
  iteration: int, decay_iterations: int, final_ratio: float
) -> float:
  """Cosine decay from 1 to ``final_ratio`` over ``decay_iterations``, then flat."""
  if decay_iterations <= 0:
    return final_ratio
  progress = min(iteration, decay_iterations) / decay_iterations
  return final_ratio + (1.0 - final_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


class SuperMimicRunner:
  """Trains the world model and the multi-encoder actor.

  Each task owns a contiguous slot of the env batch and its own goal encoder.
  All tasks share the motion-tracking reward.
  """

  cfg: SuperMimicRunnerCfg

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    cfg: SuperMimicRunnerCfg,
    task_id: str,
    motion_file: str | list[str] | None = None,
    device: str = "cuda:0",
  ):
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.motion_file = motion_file
    self.device = device

    self._init_common()
    self._init_policy()
    if cfg.init_actor_checkpoint is not None:
      _, checkpoint_dir = resolve_checkpoint(cfg.init_actor_checkpoint)
      print(f"[INFO] Loading actor from {checkpoint_dir}")
      self.policy_learner.actor.load_state_dict(
        torch.load(checkpoint_dir / "actor.pt", map_location=self.device)
      )

    sim = env.unwrapped.sim
    if not cfg.print_solver_limit_warnings:
      quiet_solver_limit_warnings(sim)
    self._sim_health = SimHealthMonitor(sim)

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self.cfg.init_wm_checkpoint is not None:
      load_wm_checkpoint(self.cfg.init_wm_checkpoint, wm, self.device)

    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics,
      self._representation,
      self.cfg.wm,
      device=self.device,
      muon=self.cfg.optimizer == "muon",
    )

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None

  def _seed_sim_history(self) -> None:
    """Seed the real-sim obs-history ring with the noised current sensor."""
    if self.cfg.history_length == 1:
      return
    seed = self._representation.add_proprio_noise(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
    history_length > 1 needs ``_seed_sim_history()`` first."""
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    """Append the noised next sensor; rows whose episode just reset repeat that
    single realization, matching the warm-start padding."""
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  @property
  def _stores_actor_obs(self) -> bool:
    """The buffer carries the real sensor only for its sole reader, the
    history warm-start (``sample_start``)."""
    return (
      self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    """Replay buffer fields."""
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    schema["sim_ctx"] = FieldSpec(self._sim_context.output_dim)
    return schema

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict,
    extra_fields: dict[str, torch.Tensor],
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Step the env, write the transition to the replay buffer and queue
    ``actor_td`` for the actor-normalizer update."""
    motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    motion_times = motion_cmd.time_steps.clone()

    raw_actions = actions.detach().clone()
    prev_action = self.action_manager.action.clone()

    next_obs, rewards, dones, extras = self.env.step(actions)

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    )
    terminated = dones.bool() & ~truncated

    fields: dict[str, torch.Tensor] = {
      "state": curr_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "motion_time": motion_times,
      "terminated": terminated,
      "truncated": truncated,
      **extra_fields,
    }
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    self._pending_norm_updates.append(
      (curr_states.clone(), raw_actions.clone(), actor_td.detach().clone())
    )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates. Call outside ``inference_mode()``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    self.world_model_learner.update_normalization(torch.cat(states), torch.cat(actions))
    self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _create_log_dir(self) -> Path:
    """Create the run directory and write its ``run_config.json``."""
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if self.cfg.run_name:
      name = f"{name}_{self.cfg.run_name}"
    log_dir = Path(self.cfg.log_root, self.task_id, name)
    log_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(
      log_dir,
      task_id=self.task_id,
      motion_file=self.motion_file,
      env_cfg=self.env.cfg,
      runner_cfg=self.cfg,
    )
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _save_checkpoint(self, log_dir: Path, step: int) -> Path:
    """Save the world model, actor, critic (and ONNX actor) for ``step``."""
    path = new_checkpoint_dir(log_dir, step)
    torch.save(self._wm.bundle(), path / WORLD_MODEL_FILE)
    torch.save(self.policy_learner.actor.state_dict(), path / "actor.pt")
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      torch.save(critic.state_dict(), path / "critic.pt")
    # Skip ONNX export on huge datasets.
    if (
      self._representation.actor_obs_mode == "proprio"
      and self.motion.time_step_total <= 15_000
    ):
      export_actor_as_onnx(
        actor=self.policy_learner.actor,
        env=self.env.unwrapped,
        path=str(path),
        run_name=log_dir.name,
        term_widths=self._representation.proprio_term_widths(self._num_actions),
      )
    path = commit_checkpoint(path)
    prune_checkpoints(
      log_dir,
      keep_last=self.cfg.keep_last_checkpoints,
      milestone_steps=self.cfg.save_interval * MILESTONE_EVERY,
    )
    print(f"[INFO] Saved checkpoint {path}")
    return path

  def _cleanup(self) -> None:
    """Close the environment and the metric writer."""
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    self.logger.close()

  def _init_policy(self) -> None:
    actor = build_actor(self.cfg, self._wm, self.device)
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]

    print("[INFO] Sim slot ranges:")
    for ts, (lo, hi) in zip(
      actor.task_specs, actor.slot_ranges(self.env.num_envs), strict=True
    ):
      print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
    critic_input_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
    )
    critic = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)

    policy_cfg = self.cfg.policy
    muon = self.cfg.optimizer == "muon"

    self.wm_env = WorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      task_specs=self._active_task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
    )
    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()

    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor, critic, self.wm_env, policy_cfg, device=self.device, muon=muon
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device, muon=muon
      )
    self._init_lr_schedule()

  def _training_stats(
    self, step: int, iterations: int, window_s: float, total_s: float
  ) -> dict[str, float]:
    """Learning rates as the optimizers hold them, progress and performance."""
    learner = self.policy_learner
    groups = {
      "wm": self.world_model_learner.optimizers,
      "actor": learner.actor_optimizers,
      "critic": getattr(learner, "critic_optimizers", []),
    }
    stats = {
      f"Train/lr_{name}": float(optimizers[0].param_groups[0]["lr"])
      for name, optimizers in groups.items()
      if optimizers
    }
    episodes = list(zip(self.logger.rewbuffer, self.logger.lenbuffer, strict=True))
    if episodes:
      # Episode reward per step over the largest per-step reward (1 = perfect).
      stats["Train/normalized_step_reward"] = sum(
        r / (max(n, 1.0) * self.wm_env.max_step_reward) for r, n in episodes
      ) / len(episodes)
    stats |= {
      "Train/env_steps": float((step + 1) * self.env.num_envs),
      "Train/replay_transitions": float(
        self.replay_buffer.num_transitions * self.env.num_envs
      ),
      "Perf/iterations_per_s": iterations / max(window_s, 1e-6),
      "Perf/elapsed_hours": total_s / 3600.0,
    }
    if torch.cuda.is_available():
      free, total = torch.cuda.mem_get_info()
      stats |= {
        "Perf/gpu_mem_allocated_gb": torch.cuda.memory_allocated() / 2**30,
        "Perf/gpu_mem_peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
        "Perf/gpu_mem_device_used_gb": (total - free) / 2**30,
      }
    return stats

  def _optimizers(self) -> list[torch.optim.Optimizer]:
    """Every optimizer the training loop steps: world model, actor, critic."""
    optimizers = [
      *self.world_model_learner.optimizers,
      *self.policy_learner.actor_optimizers,
    ]
    return optimizers + list(getattr(self.policy_learner, "critic_optimizers", []))

  def _init_lr_schedule(self) -> None:
    """Record each param group's initial learning rate for the schedule."""
    self._lr_groups = [
      (group, float(group["lr"]))
      for optimizer in self._optimizers()
      for group in optimizer.param_groups
    ]
    self._actor_groups = {
      id(group)
      for optimizer in self.policy_learner.actor_optimizers
      for group in optimizer.param_groups
    }
    needs_tensor_lr = self.cfg.lr_schedule != "constant" or self._actor_lr_shaped()
    if needs_tensor_lr and any(
      not torch.is_tensor(group["lr"]) for group, _ in self._lr_groups
    ):
      raise ValueError(
        "lr_schedule='cosine' and actor_freeze_iterations need --runner.optimizer "
        "adam: Muon's learning rate is fixed once its update is captured"
      )

  def _actor_lr_shaped(self) -> bool:
    cfg = self.cfg
    return (
      cfg.actor_freeze_iterations > 0
      or cfg.actor_warmup_iterations > 0
      or cfg.actor_lr_scale != 1.0
    )

  def _actor_lr_factor(self, iteration: int) -> float:
    """Freeze, then linear warmup, times ``actor_lr_scale``."""
    since = iteration - self.cfg.actor_freeze_iterations
    if since < 0:
      return 0.0
    warmup = self.cfg.actor_warmup_iterations
    ramp = min(1.0, (since + 1) / warmup) if warmup > 0 else 1.0
    return self.cfg.actor_lr_scale * ramp

  def _apply_lr_schedule(self, iteration: int) -> float:
    """Set every learning rate for ``iteration``; returns the scale factor."""
    if self.cfg.lr_schedule == "constant" and not self._actor_lr_shaped():
      return 1.0
    actor_factor = self._actor_lr_factor(iteration)
    factor = (
      1.0
      if self.cfg.lr_schedule == "constant"
      else cosine_lr_factor(
        iteration, self.cfg.lr_decay_iterations, self.cfg.lr_final_ratio
      )
    )
    for group, initial in self._lr_groups:
      scale = actor_factor if id(group) in self._actor_groups else 1.0
      group["lr"].fill_(initial * factor * scale)
    return factor

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs == "proprio"
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio,
    )
    goals = {
      ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state)
      for ts in self._active_task_specs
    }
    return build_actor_obs_td(goals, self._collection_history(sensor))

  def _configure_reset_sampling(self) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    expected = (
      "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
    )
    if env_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{self.cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{env_mode}'; resolve it "
        "into the env cfg before env creation ('external' also needs an mjlab with "
        "MotionCommand external-mode support)"
      )
    if self.cfg.sampling_mode != "return":
      return
    self._sampler = ReturnSampler(
      cfg=self.cfg.return_sampler,
      bin_count=self.motion_cmd.bin_count,
      frame_count=self.motion.time_step_total,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      device=self.device,
    )

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)

      # Pre-step frames; env.step() advances time_steps in place.
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )

      actions = self.policy_learner.actor(actor_td)
      if self.cfg.action_noise_std > 0.0:
        noise = self.cfg.action_noise_std * torch.randn_like(actions)
        actions = actions + noise
        self._noise_rms = noise.square().mean().sqrt()

      extra_fields = {"sim_ctx": sim_ctx}
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
      )
      self._sim_health.record()
      self._advance_sim_history(next_obs["actor"].to(self.device), dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

      if self._sampler is not None:
        # A failure on a step that also times out counts as the time-out.
        manager = self.env.unwrapped.termination_manager
        truncated = manager.time_outs.to(self.device, torch.bool)
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        weights = self._sampler.record(
          motion_times,
          rewards,
          terminated.to(self.device, torch.bool) & ~truncated,
          clip_end,
          truncated & ~clip_end,
        )
        if weights is not None:
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return self.env.num_envs

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    self.policy_learner.actor.train()
    for actor_td in actor_inputs:
      self.policy_learner.actor.update_normalization(actor_td)

  def run(self) -> None:
    log_dir = self._create_log_dir()
    self.logger.open(log_dir)
    self._last_step = -1
    self._last_saved_step = -1
    self._stop_signals = 0
    # Ctrl+C (which a terminal also delivers through `uv run`) and `kill` ask
    # the loop to stop after the current iteration and save; see _on_stop_signal.
    handlers = {
      sig: signal.signal(sig, self._on_stop_signal)
      for sig in (signal.SIGINT, signal.SIGTERM)
    }
    forced = False
    try:
      try:
        self._train_loop(log_dir)
      except KeyboardInterrupt:
        forced = True
        print("[WARN] Forced stop: the last step is not saved")
      except Exception:
        (log_dir / "error.log").write_text(traceback.format_exc())
        print(f"[ERROR] Training failed; traceback saved to {log_dir / 'error.log'}")
        raise
      if not forced and self._last_step > self._last_saved_step:
        self._save_checkpoint(log_dir, self._last_step)
    finally:
      for sig, handler in handlers.items():
        signal.signal(sig, handler)
      self._cleanup()

  def _on_stop_signal(self, signum: int, frame: object) -> None:
    """First signal: stop after this iteration and save. A third forces quit."""
    del frame
    self._stop_signals += 1
    if self._stop_signals == 1:
      print(
        f"[INFO] Signal {signum}: stopping after this iteration and saving a "
        "checkpoint (send it 2 more times to force quit without saving)",
        flush=True,
      )
    elif self._stop_signals >= 3:
      raise KeyboardInterrupt

  def _train_loop(self, log_dir: Path) -> None:
    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, float | torch.Tensor] = {}
    log_count = 0
    loop_start = time.time()
    last_log_step = -1
    wm_updates = policy_updates = 0

    for step in range(self.cfg.max_iterations):
      self._apply_lr_schedule(step)
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = (
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        )
        starts = (
          sample_start(
            self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size
          )
          for _ in range(self.cfg.policy.num_batches)
        )

        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_updates += 1
        wm_learn_time += time.time() - start_wm_time

        start_policy_time = time.time()
        policy_logs = self.policy_learner.update(starts)
        policy_updates += 1
        policy_learn_time += time.time() - start_policy_time

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      if step % self.cfg.log_interval == 0:
        elapsed_time = time.time() - start_time
        total_train_time = wm_learn_time + policy_learn_time
        collect_time = elapsed_time - total_train_time

        if self.cfg.action_noise_std > 0.0:
          loss_dict["Train/action_noise_rms"] = self._noise_rms.clone()
        loss_dict |= self._training_stats(
          step, step - last_log_step, elapsed_time, time.time() - loop_start
        )
        loss_dict["Train/wm_updates"] = wm_updates
        loss_dict["Train/policy_updates"] = policy_updates
        loss_dict |= self._sim_health.stats()
        last_log_step = step
        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=collect_time,
          wm_learn_time=wm_learn_time,
          policy_learn_time=policy_learn_time,
          loss_dict=loss_dict,
          num_collected_steps=num_collected_steps,
          global_step=step,
        )

        log_count += 1
        start_time = time.time()
        wm_learn_time = 0
        policy_learn_time = 0
        num_collected_steps = 0

      if step % self.cfg.save_interval == 0:
        self._save_checkpoint(log_dir, step)
        self._last_saved_step = step
      self._last_step = step
      if self._stop_signals:
        print(f"[INFO] Stopped at iteration {step}")
        break
