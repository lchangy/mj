"""PPO extension with terrain-conditioned auxiliary losses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from mjlab.tasks.terrain_conditioned.rl.models import TerrainActorModel


def _clone_obs(obs: TensorDict) -> TensorDict:
  return obs.detach().clone()


def _schedule_phase(privileged_context_ratio: float) -> str:
  if privileged_context_ratio >= 1.0 - 1.0e-6:
    return "privileged"
  if privileged_context_ratio <= 1.0e-6:
    return "student"
  return "annealing"


_PHASE_IDS = {
  "privileged": 0.0,
  "annealing": 1.0,
  "student": 2.0,
}
_STAGE_RATIO = {
  "privileged": 1.0,
  "student": 0.0,
}
_VALID_LEARNING_STAGES = {"auto", "privileged", "annealing", "student"}
_TENSORBOARD_LOG_KEYS = frozenset(
  {
    "value",
    "surrogate",
    "entropy",
    "learning_rate",
    "schedule/gate_temperature",
    "schedule/residual_scale",
    "schedule/privileged_context_ratio",
    "schedule/privileged_beta_ratio",
    "schedule/learning_phase",
    "terrain/aux_loss",
    "aux/est",
    "aux/byol",
    "aux/byol_pair",
    "aux/byol_relation",
    "aux/byol_variance",
    "aux/next",
    "aux/gate",
    "aux/gate_balance",
    "aux/gate_beta_balance",
    "aux/context_u_decorr",
    "aux/u_dyn_ssl_decorr",
    "aux/beta_consistency",
    "aux/beta_hat",
    "aux/height_recon",
    "aux/contact_recon",
    "terrain/est_z2_mse",
    "terrain/est_z3_mse",
    "terrain/est_b_mse",
    "terrain/height_recon_mse",
    "terrain/contact_recon_bce",
    "terrain/contact_bit_rate",
    "terrain/byol_strong_aug_ratio",
    "terrain/teacher_context_mse",
    "terrain/context_u_corr_abs",
    "terrain/u_dyn_ssl_corr_abs",
    "terrain/beta_keep_fraction",
    "terrain/beta_hat_acc",
    "terrain/beta_hat_confidence",
    "terrain/beta_hat_entropy",
    "terrain/gate_entropy",
    "terrain/gate_max_prob",
    "terrain/gate_min_load",
    "terrain/gate_max_load",
    "terrain/gate_dead_expert_count",
    "terrain/gate_beta_mi",
    "terrain/gate_effective_experts",
    "terrain/gate_specialization_score",
    "terrain/action_mean_abs",
    "terrain/base_action_norm",
    "terrain/residual_action_norm",
  }
)


def _is_tensorboard_log_key(key: str) -> bool:
  if key in _TENSORBOARD_LOG_KEYS:
    return True
  if key.startswith("terrain/gate_expert_") and key.endswith("_mean"):
    return True
  return key.startswith("terrain/beta_") and key.endswith("_frac")


class TerrainPPO(PPO):
  """PPO with UniLab-style terrain auxiliary objectives."""

  def __init__(
    self,
    *args: Any,
    terrain_policy: dict[str, Any] | None = None,
    **kwargs: Any,
  ) -> None:
    self.terrain_policy_cfg = terrain_policy or {}
    self.next_observations: TensorDict | None = None
    self._next_obs_step = 0
    self.update_count = 0
    super().__init__(*args, **kwargs)
    if not self.terrain_policy_cfg and hasattr(self.actor, "terrain_policy_cfg"):
      self.terrain_policy_cfg = dict(cast(Any, self.actor).terrain_policy_cfg)
    self.ema_tau = float(self.terrain_policy_cfg.get("ema_tau", 0.99))
    self.learning_stage = str(self.terrain_policy_cfg.get("learning_stage", "auto"))
    if self.learning_stage not in _VALID_LEARNING_STAGES:
      raise ValueError(
        "Terrain learning_stage must be one of "
        f"{sorted(_VALID_LEARNING_STAGES)}, got {self.learning_stage!r}."
      )
    self.current_learning_phase = "privileged"

  def _ensure_next_observations(self, obs: TensorDict) -> None:
    if self.next_observations is not None:
      return
    self.next_observations = TensorDict(
      {
        key: torch.zeros(
          self.storage.num_transitions_per_env,
          *value.shape,
          dtype=value.dtype,
          device=self.device,
        )
        for key, value in obs.items()
      },
      batch_size=[self.storage.num_transitions_per_env, self.storage.num_envs],
      device=self.device,
    )
    self._next_obs_step = 0

  def process_env_step(
    self,
    obs: TensorDict,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    extras: dict[str, torch.Tensor],
  ) -> None:
    self._ensure_next_observations(obs)
    assert self.next_observations is not None
    if self._next_obs_step >= self.storage.num_transitions_per_env:
      raise OverflowError("Terrain next-observation buffer overflow.")
    obs_clone = _clone_obs(obs)
    for key in obs.keys():
      dst = cast(torch.Tensor, self.next_observations[key][self._next_obs_step])
      src = cast(torch.Tensor, obs_clone[key])
      dst.copy_(src)
    self._next_obs_step += 1
    super().process_env_step(obs, rewards, dones, extras)

  def _next_observations_flat(self) -> TensorDict:
    next_observations = self.next_observations
    if next_observations is None:
      raise RuntimeError("TerrainPPO.update() called without next observations.")
    return cast(TensorDict, next_observations.flatten(0, 1))

  def _clear_aux_storage(self) -> None:
    self.next_observations = None
    self._next_obs_step = 0

  def _update_learning_rate_from_kl(
    self,
    old_distribution_params: tuple[torch.Tensor, ...],
    distribution_params: tuple[torch.Tensor, ...],
  ) -> None:
    if self.desired_kl is None or self.schedule != "adaptive":
      return
    with torch.inference_mode():
      kl = self.actor.get_kl_divergence(
        old_distribution_params,
        distribution_params,
      )
      kl_mean = torch.mean(kl)
      if self.is_multi_gpu:
        dist_api = cast(Any, dist)
        dist_api.all_reduce(kl_mean, op=dist_api.ReduceOp.SUM)
        kl_mean /= self.gpu_world_size
      if self.gpu_global_rank == 0:
        if kl_mean > self.desired_kl * 2.0:
          self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
          self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
      if self.is_multi_gpu:
        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
        cast(Any, dist).broadcast(lr_tensor, src=0)
        self.learning_rate = lr_tensor.item()
      for param_group in self.optimizer.param_groups:
        param_group["lr"] = self.learning_rate

  def _linear_schedule_value(
    self,
    cfg: Mapping[str, Any] | None,
    default: float,
  ) -> float:
    if cfg is None:
      return default
    initial = float(cfg.get("initial", default))
    final = float(cfg.get("final", initial))
    start_update = int(cfg.get("start_update", 0))
    duration = max(int(cfg.get("duration_updates", 1)), 1)
    progress = min(max((self.update_count - start_update) / duration, 0.0), 1.0)
    return initial + progress * (final - initial)

  def _scheduled_loss_scales(self) -> dict[str, float]:
    schedule = self.terrain_policy_cfg.get("loss_schedule")
    if not isinstance(schedule, Mapping):
      return {}
    warmup_updates = int(schedule.get("warmup_updates", 0))
    decay_updates = max(int(schedule.get("decay_updates", 1)), 1)
    progress = min(
      max((self.update_count - warmup_updates) / decay_updates, 0.0),
      1.0,
    )
    final_scales = schedule.get("final_scales", {})
    if not isinstance(final_scales, Mapping):
      return {}
    return {
      str(name): 1.0 + progress * (float(final_scale) - 1.0)
      for name, final_scale in final_scales.items()
    }

  def _apply_policy_schedules(self, actor: TerrainActorModel) -> dict[str, float]:
    gate_temperature = self._linear_schedule_value(
      cast(
        Mapping[str, Any] | None,
        self.terrain_policy_cfg.get("gate_temperature_schedule"),
      ),
      float(self.terrain_policy_cfg.get("gate_temperature", 1.0)),
    )
    residual_cfg = self.terrain_policy_cfg.get("residual_moe", {})
    residual_default = 0.5
    if isinstance(residual_cfg, Mapping):
      residual_default = float(residual_cfg.get("scale", residual_default))
    residual_scale = self._linear_schedule_value(
      cast(
        Mapping[str, Any] | None, self.terrain_policy_cfg.get("residual_scale_schedule")
      ),
      residual_default,
    )
    actor.set_gate_temperature(gate_temperature)
    actor.set_residual_scale(residual_scale)
    actor.set_update_count(self.update_count)
    privileged_context_ratio = self._privileged_context_ratio()
    privileged_beta_ratio = self._privileged_beta_ratio()
    phase = (
      self.learning_stage
      if self.learning_stage != "auto"
      else _schedule_phase(privileged_context_ratio)
    )
    self.current_learning_phase = phase
    actor.set_privileged_context_ratio(privileged_context_ratio)
    actor.set_privileged_beta_ratio(privileged_beta_ratio)
    return {
      "schedule/gate_temperature": gate_temperature,
      "schedule/residual_scale": residual_scale,
      "schedule/privileged_context_ratio": privileged_context_ratio,
      "schedule/privileged_beta_ratio": privileged_beta_ratio,
      "schedule/learning_phase": _PHASE_IDS[phase],
    }

  def _privileged_context_ratio(self) -> float:
    if self.learning_stage in _STAGE_RATIO:
      return _STAGE_RATIO[self.learning_stage]
    if self.learning_stage == "annealing":
      return self._annealing_stage_ratio()
    return self._linear_schedule_value(
      cast(
        Mapping[str, Any] | None,
        self.terrain_policy_cfg.get("privileged_context_schedule"),
      ),
      float(self.terrain_policy_cfg.get("privileged_context_initial_ratio", 0.0)),
    )

  def _privileged_beta_ratio(self) -> float:
    if self.learning_stage in _STAGE_RATIO:
      return _STAGE_RATIO[self.learning_stage]
    if self.learning_stage == "annealing":
      return self._annealing_beta_ratio()
    return self._linear_schedule_value(
      cast(
        Mapping[str, Any] | None,
        self.terrain_policy_cfg.get("privileged_beta_schedule"),
      ),
      float(self.terrain_policy_cfg.get("privileged_beta_initial_ratio", 1.0)),
    )

  def _annealing_stage_ratio(self) -> float:
    schedule = self.terrain_policy_cfg.get("privileged_context_schedule")
    if not isinstance(schedule, Mapping):
      return float(self.terrain_policy_cfg.get("privileged_context_initial_ratio", 0.0))
    initial = float(
      schedule.get(
        "initial",
        self.terrain_policy_cfg.get("privileged_context_initial_ratio", 0.0),
      )
    )
    final = float(schedule.get("final", initial))
    duration = max(int(schedule.get("duration_updates", 1)), 1)
    progress = min(max(self.update_count / duration, 0.0), 1.0)
    return initial + progress * (final - initial)

  def _annealing_beta_ratio(self) -> float:
    schedule = self.terrain_policy_cfg.get("privileged_beta_schedule")
    if not isinstance(schedule, Mapping):
      return float(self.terrain_policy_cfg.get("privileged_beta_initial_ratio", 1.0))
    initial = float(
      schedule.get(
        "initial",
        self.terrain_policy_cfg.get("privileged_beta_initial_ratio", 1.0),
      )
    )
    final = float(schedule.get("final", initial))
    duration = max(int(schedule.get("duration_updates", 1)), 1)
    progress = min(max(self.update_count / duration, 0.0), 1.0)
    return initial + progress * (final - initial)

  def checkpoint_phase(self) -> str:
    return self.current_learning_phase

  def save(self) -> dict[str, Any]:
    saved = super().save()
    saved["terrain_state"] = {
      "update_count": self.update_count,
      "learning_stage": self.learning_stage,
      "current_learning_phase": self.current_learning_phase,
    }
    return saved

  def load(
    self,
    loaded_dict: dict[str, Any],
    load_cfg: dict[str, Any] | None,
    strict: bool,
  ) -> bool:
    load_iteration = super().load(loaded_dict, load_cfg, strict)
    terrain_state = loaded_dict.get("terrain_state")
    if isinstance(terrain_state, Mapping):
      self.update_count = int(terrain_state.get("update_count", self.update_count))
      self.learning_stage = str(
        terrain_state.get("learning_stage", self.learning_stage)
      )
      self.current_learning_phase = str(
        terrain_state.get("current_learning_phase", self.current_learning_phase)
      )
    elif load_iteration and "iter" in loaded_dict:
      self.update_count = int(loaded_dict["iter"])
    return load_iteration

  def act(self, obs: TensorDict) -> torch.Tensor:
    self._apply_policy_schedules(cast(TerrainActorModel, self.actor))
    return super().act(obs)

  def update(self) -> dict[str, float]:
    if self.actor.is_recurrent or self.critic.is_recurrent:
      raise NotImplementedError("TerrainPPO uses flattened history, not RNN state.")
    if self.symmetry is not None:
      raise NotImplementedError("TerrainPPO does not support symmetry augmentation.")

    actor = cast(TerrainActorModel, self.actor)
    schedule_metrics = self._apply_policy_schedules(actor)
    loss_scales = self._scheduled_loss_scales()
    next_obs_flat = self._next_observations_flat()
    batch_size = self.storage.num_envs * self.storage.num_transitions_per_env
    mini_batch_size = batch_size // self.num_mini_batches
    if mini_batch_size <= 0:
      raise ValueError(
        f"TerrainPPO mini_batch_size must be positive; batch_size={batch_size}, "
        f"num_mini_batches={self.num_mini_batches}."
      )
    usable_batch_size = mini_batch_size * self.num_mini_batches

    observations = cast(TensorDict, self.storage.observations.flatten(0, 1))
    actions = cast(torch.Tensor, self.storage.actions.flatten(0, 1))
    old_values = cast(torch.Tensor, self.storage.values.flatten(0, 1))
    returns = cast(torch.Tensor, self.storage.returns.flatten(0, 1))
    advantages = cast(torch.Tensor, self.storage.advantages.flatten(0, 1))
    old_actions_log_prob = cast(
      torch.Tensor,
      self.storage.actions_log_prob.flatten(0, 1),
    )
    distribution_params = self.storage.distribution_params
    if distribution_params is None:
      raise RuntimeError("TerrainPPO.update() called before actor distribution params.")
    old_distribution_params = tuple(p.flatten(0, 1) for p in distribution_params)

    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    aux_sums: dict[str, float] = {}
    num_updates = 0

    for _epoch in range(self.num_learning_epochs):
      indices = torch.randperm(usable_batch_size, device=self.device)
      for mini_batch_index in range(self.num_mini_batches):
        start = mini_batch_index * mini_batch_size
        stop = (mini_batch_index + 1) * mini_batch_size
        batch_idx = indices[start:stop]

        batch_obs = cast(TensorDict, observations[batch_idx])
        batch_next_obs = cast(TensorDict, next_obs_flat[batch_idx])
        batch_actions = actions[batch_idx]
        batch_old_values = old_values[batch_idx]
        batch_returns = returns[batch_idx]
        batch_advantages = advantages[batch_idx]
        batch_old_actions_log_prob = old_actions_log_prob[batch_idx]
        batch_old_distribution_params = tuple(
          p[batch_idx] for p in old_distribution_params
        )

        if self.normalize_advantage_per_mini_batch:
          batch_advantages = (batch_advantages - batch_advantages.mean()) / (
            batch_advantages.std() + 1.0e-8
          )

        self.actor(batch_obs, stochastic_output=True)
        actions_log_prob = self.actor.get_output_log_prob(batch_actions)
        values = self.critic(batch_obs)
        distribution_params = tuple(self.actor.output_distribution_params)
        entropy = self.actor.output_entropy

        self._update_learning_rate_from_kl(
          batch_old_distribution_params,
          distribution_params,
        )

        ratio = torch.exp(actions_log_prob - torch.squeeze(batch_old_actions_log_prob))
        surrogate = -torch.squeeze(batch_advantages) * ratio
        surrogate_clipped = -torch.squeeze(batch_advantages) * torch.clamp(
          ratio,
          1.0 - self.clip_param,
          1.0 + self.clip_param,
        )
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

        if self.use_clipped_value_loss:
          value_clipped = batch_old_values + (values - batch_old_values).clamp(
            -self.clip_param,
            self.clip_param,
          )
          value_losses = (values - batch_returns).pow(2)
          value_losses_clipped = (value_clipped - batch_returns).pow(2)
          value_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
          value_loss = (batch_returns - values).pow(2).mean()

        ppo_loss = (
          surrogate_loss
          + self.value_loss_coef * value_loss
          - self.entropy_coef * entropy.mean()
        )
        batch_actor_obs = cast(torch.Tensor, batch_obs["actor"])
        batch_next_actor_obs = cast(torch.Tensor, batch_next_obs["actor"])
        batch_critic_obs = cast(torch.Tensor | None, batch_obs.get("critic"))
        aux_loss, aux_metrics = actor.auxiliary_losses(
          obs_flat=batch_actor_obs,
          next_obs_flat=batch_next_actor_obs,
          critic_obs_flat=batch_critic_obs,
          actions_flat=batch_actions,
          loss_scales=loss_scales,
        )
        loss = ppo_loss + aux_loss

        self.optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
          self.reduce_parameters()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.optimizer.step()
        actor.ema_update(self.ema_tau)

        mean_value_loss += float(value_loss.item())
        mean_surrogate_loss += float(surrogate_loss.item())
        mean_entropy += float(entropy.mean().item())
        for key, value in aux_metrics.items():
          aux_sums[key] = aux_sums.get(key, 0.0) + float(value.item())
        num_updates += 1

    num_updates = max(num_updates, 1)
    loss_dict = {
      "value": mean_value_loss / num_updates,
      "surrogate": mean_surrogate_loss / num_updates,
      "entropy": mean_entropy / num_updates,
      "learning_rate": self.learning_rate,
    }
    for key, value in aux_sums.items():
      loss_dict[key] = value / num_updates
    loss_dict.update(schedule_metrics)
    loss_dict["terrain/aux_loss"] = loss_dict.get("aux/weighted", 0.0)
    loss_dict = {
      key: value for key, value in loss_dict.items() if _is_tensorboard_log_key(key)
    }

    self.storage.clear()
    self._clear_aux_storage()
    self.update_count += 1
    return loss_dict
