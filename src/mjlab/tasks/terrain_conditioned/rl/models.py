"""Terrain-conditioned RSL-RL models."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, HiddenState
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict


def _activation(name: str) -> nn.Module:
  normalized = name.strip().lower()
  if normalized == "elu":
    return nn.ELU()
  if normalized == "relu":
    return nn.ReLU()
  if normalized == "tanh":
    return nn.Tanh()
  if normalized == "gelu":
    return nn.GELU()
  if normalized in {"silu", "swish"}:
    return nn.SiLU()
  if normalized == "identity":
    return nn.Identity()
  raise ValueError(f"Unsupported activation: {name!r}")


def _slice_tensor(
  x: torch.Tensor,
  spec: Mapping[str, Any] | None,
  *,
  name: str,
) -> torch.Tensor:
  if spec is None:
    raise ValueError(f"Missing terrain policy slice config for {name!r}")

  ranges = spec.get("ranges")
  if ranges is not None:
    if not isinstance(ranges, Sequence) or len(ranges) == 0:
      raise ValueError(f"Slice ranges for {name!r} must be non-empty")
    parts: list[torch.Tensor] = []
    for idx, part in enumerate(ranges):
      if isinstance(part, Mapping):
        part_spec = cast(Mapping[str, Any], part)
      elif isinstance(part, Sequence) and len(part) == 2:
        part_spec = {"start": int(part[0]), "dim": int(part[1])}
      else:
        raise ValueError(
          f"Slice range {name!r}[{idx}] must be [start, dim] or a mapping"
        )
      parts.append(_slice_tensor(x, part_spec, name=f"{name}[{idx}]"))
    return torch.cat(parts, dim=-1)

  start = int(spec.get("start", 0))
  dim = int(spec.get("dim", 0))
  end = start + dim
  if start < 0 or dim < 0 or end > x.shape[-1]:
    raise ValueError(
      f"Slice {name!r} [{start}:{end}] is outside tensor width {x.shape[-1]}"
    )
  return x[..., start:end]


def _mean_l2_norm(x: torch.Tensor) -> torch.Tensor:
  return torch.linalg.vector_norm(x, dim=-1).mean()


def _cross_correlation_stats(
  lhs: torch.Tensor,
  rhs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  zero = (lhs.sum() + rhs.sum()) * 0.0
  if lhs.shape[0] < 2:
    return zero, zero
  lhs_centered = lhs - lhs.mean(dim=0, keepdim=True)
  rhs_centered = rhs - rhs.mean(dim=0, keepdim=True)
  lhs_norm = lhs_centered / (
    torch.linalg.vector_norm(lhs_centered, dim=0, keepdim=True) + 1.0e-6
  )
  rhs_norm = rhs_centered / (
    torch.linalg.vector_norm(rhs_centered, dim=0, keepdim=True) + 1.0e-6
  )
  corr = lhs_norm.transpose(0, 1) @ rhs_norm
  return corr.pow(2).mean(), corr.abs().mean()


def _safe_entropy(probs: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
  return -(probs * torch.log(probs + 1.0e-8)).sum(dim=dim)


def _gate_specialization_metrics(
  gate: torch.Tensor,
  beta_id: torch.Tensor,
  beta_dim: int,
) -> dict[str, torch.Tensor]:
  zero = gate.sum() * 0.0
  mean_gate = gate.mean(dim=0)
  effective_experts = torch.exp(_safe_entropy(mean_gate, dim=0))
  max_prob = gate.max(dim=-1).values.mean()
  denom = max(float(gate.shape[-1] - 1), 1.0)
  specialization = (max_prob - 1.0 / gate.shape[-1]) * gate.shape[-1] / denom
  specialization = torch.clamp(specialization, 0.0, 1.0)

  if gate.shape[0] == 0:
    beta_mi = zero
  else:
    beta_one_hot = F.one_hot(beta_id, num_classes=beta_dim).to(gate.dtype)
    p_beta = beta_one_hot.mean(dim=0)
    p_expert = mean_gate
    p_joint = beta_one_hot.transpose(0, 1) @ gate / gate.shape[0]
    expected = p_beta.unsqueeze(1) * p_expert.unsqueeze(0)
    beta_mi = (
      p_joint * (torch.log(p_joint + 1.0e-8) - torch.log(expected + 1.0e-8))
    ).sum()

  return {
    "terrain/gate_beta_mi": beta_mi,
    "terrain/gate_effective_experts": effective_experts,
    "terrain/gate_specialization_score": specialization,
  }


def _detach_metrics(metrics: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
  return {key: value.detach() for key, value in metrics.items()}


@dataclass(frozen=True)
class _TerrainPolicyDims:
  one_step_obs_dim: int
  history_len: int
  obs_u_dim: int
  obs_dyn_dim: int
  command_dim: int
  beta_dim: int
  beta_embed_dim: int
  z1_dim: int
  z2_dim: int
  z3_dim: int
  b_dim: int
  u_dyn_dim: int
  u_ssl_dim: int
  u_dim: int
  obs_enc_dim: int

  @property
  def context_dim(self) -> int:
    return self.z1_dim + self.z2_dim + self.z3_dim + self.b_dim

  @property
  def actor_input_dim(self) -> int:
    return (
      self.one_step_obs_dim
      + self.beta_embed_dim
      + self.command_dim
      + self.context_dim
      + self.u_dim
    )

  @property
  def film_condition_dim(self) -> int:
    return self.beta_embed_dim + self.context_dim + self.u_dim + self.command_dim


@dataclass(frozen=True)
class _TerrainBackboneOutput:
  mean: torch.Tensor
  residual_mean: torch.Tensor
  base_mean: torch.Tensor
  gate_logits: torch.Tensor
  gate: torch.Tensor
  beta_id: torch.Tensor
  beta_hat_logits: torch.Tensor
  context: torch.Tensor
  policy_context: torch.Tensor
  z1_hat: torch.Tensor
  z2_hat: torch.Tensor
  z3_hat: torch.Tensor
  b_hat: torch.Tensor
  u_dyn: torch.Tensor
  u_ssl: torch.Tensor
  u: torch.Tensor
  context_features: torch.Tensor
  u_dyn_features: torch.Tensor
  u_ssl_features: torch.Tensor
  obs_dyn: torch.Tensor
  beta_keep_fraction: torch.Tensor
  privileged_context_ratio: torch.Tensor
  privileged_context_available: torch.Tensor
  teacher_context_error: torch.Tensor


class _FiLMExpert(nn.Module):
  def __init__(
    self,
    input_dim: int,
    condition_dim: int,
    output_dim: int,
    hidden_dims: Sequence[int],
    activation: str,
  ) -> None:
    super().__init__()
    if len(hidden_dims) == 0:
      raise ValueError("Terrain FiLM expert hidden_dims must not be empty")
    self.layers = nn.ModuleList()
    self.film_layers = nn.ModuleList()
    self.activation = _activation(activation)

    last_dim = input_dim
    for hidden_dim in hidden_dims:
      hidden_dim = int(hidden_dim)
      self.layers.append(nn.Linear(last_dim, hidden_dim))
      film = nn.Linear(condition_dim, hidden_dim * 2)
      nn.init.zeros_(film.weight)
      nn.init.zeros_(film.bias)
      film.bias.data[:hidden_dim].fill_(1.0)
      self.film_layers.append(film)
      last_dim = hidden_dim
    self.output = nn.Linear(last_dim, output_dim)

  def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    h = x
    for layer, film_layer in zip(self.layers, self.film_layers, strict=True):
      h = layer(h)
      gamma, beta = torch.chunk(film_layer(condition), 2, dim=-1)
      h = self.activation(gamma * h + beta)
    return self.output(h)


class _TerrainActorBackbone(nn.Module):
  def __init__(
    self,
    latent_dim: int,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int],
    activation: str,
    terrain_policy_cfg: dict[str, Any],
  ) -> None:
    super().__init__()
    del latent_dim
    dims_cfg = terrain_policy_cfg.get("dims", {})
    u_dyn_dim = int(dims_cfg.get("u_dyn_dim", 8))
    u_ssl_dim = int(dims_cfg.get("u_ssl_dim", int(dims_cfg.get("u_dim", 8))))
    u_dim = int(dims_cfg.get("u_dim", u_dyn_dim + u_ssl_dim))
    self.dims = _TerrainPolicyDims(
      one_step_obs_dim=int(dims_cfg.get("one_step_obs_dim", 49)),
      history_len=int(dims_cfg.get("history_len", 4)),
      obs_u_dim=int(dims_cfg.get("obs_u_dim", 42)),
      obs_dyn_dim=int(dims_cfg.get("obs_dyn_dim", 30)),
      command_dim=int(dims_cfg.get("command_dim", 3)),
      beta_dim=int(dims_cfg.get("beta_dim", 4)),
      beta_embed_dim=int(dims_cfg.get("beta_embed_dim", 8)),
      z1_dim=int(dims_cfg.get("z1_dim", 8)),
      z2_dim=int(dims_cfg.get("z2_dim", 8)),
      z3_dim=int(dims_cfg.get("z3_dim", 16)),
      b_dim=int(dims_cfg.get("b_dim", 3)),
      u_dyn_dim=u_dyn_dim,
      u_ssl_dim=u_ssl_dim,
      u_dim=u_dim,
      obs_enc_dim=int(dims_cfg.get("obs_enc_dim", 32)),
    )
    if self.dims.u_dim != self.dims.u_dyn_dim + self.dims.u_ssl_dim:
      raise ValueError(
        "Terrain u_dim must equal u_dyn_dim + u_ssl_dim, got "
        f"{self.dims.u_dim} != {self.dims.u_dyn_dim} + {self.dims.u_ssl_dim}."
      )
    self.slices = terrain_policy_cfg.get("slices", {})
    self.loss_weights = terrain_policy_cfg.get("loss_weights", {})
    self.estimator_loss_weights = terrain_policy_cfg.get("estimator_loss_weights", {})
    self.num_experts = int(terrain_policy_cfg.get("num_experts", 4))
    self.gate_temperature = float(terrain_policy_cfg.get("gate_temperature", 1.0))
    self.privileged_context_ratio = float(
      terrain_policy_cfg.get("privileged_context_initial_ratio", 0.0)
    )
    self.gate_env_alpha = float(terrain_policy_cfg.get("gate_env_alpha", 0.25))
    self.byol_aug_noise_std = float(terrain_policy_cfg.get("byol_aug_noise_std", 0.01))
    self.byol_aug_dropout = float(terrain_policy_cfg.get("byol_aug_dropout", 0.0))
    self.context_u_routing = str(
      terrain_policy_cfg.get("context_u_routing", "separated")
    )
    if self.context_u_routing not in {"separated", "legacy"}:
      raise ValueError(f"Unsupported context_u_routing: {self.context_u_routing!r}")
    self.dead_expert_threshold = float(
      terrain_policy_cfg.get("dead_expert_threshold", 0.02)
    )
    self.beta_dropout_prob = float(terrain_policy_cfg.get("beta_dropout_prob", 0.0))
    if self.beta_dropout_prob < 0.0 or self.beta_dropout_prob >= 1.0:
      raise ValueError(
        f"beta_dropout_prob must be in [0, 1), got {self.beta_dropout_prob}."
      )
    self.temporal_arch = str(
      terrain_policy_cfg.get("temporal_arch", "shared_lstm_heads")
    )
    if self.temporal_arch != "shared_lstm_heads":
      raise ValueError(f"Unsupported terrain temporal_arch: {self.temporal_arch!r}")
    self.context_conditioning = str(
      terrain_policy_cfg.get("context_conditioning", "history_only")
    )
    if self.context_conditioning != "history_only":
      raise ValueError(
        f"Unsupported terrain context_conditioning: {self.context_conditioning!r}"
      )
    self.use_obs_dyn_encoder_in_policy = bool(
      terrain_policy_cfg.get("use_obs_dyn_encoder_in_policy", True)
    )

    shared_lstm_hidden_dim = int(terrain_policy_cfg.get("shared_lstm_hidden_dim", 128))
    context_adapter_dim = int(terrain_policy_cfg.get("context_adapter_dim", 128))
    u_adapter_dim = int(terrain_policy_cfg.get("u_adapter_dim", 64))
    self.shared_lstm = nn.LSTM(
      input_size=self.dims.obs_u_dim,
      hidden_size=shared_lstm_hidden_dim,
      batch_first=True,
    )
    self.context_adapter = MLP(
      shared_lstm_hidden_dim,
      context_adapter_dim,
      (128,),
      activation,
    )
    self.z1_head = MLP(context_adapter_dim, self.dims.z1_dim, (128, 64), activation)
    self.z2_head = MLP(context_adapter_dim, self.dims.z2_dim, (128, 64), activation)
    self.z3_head = MLP(context_adapter_dim, self.dims.z3_dim, (128, 64), activation)
    self.b_head = MLP(context_adapter_dim, self.dims.b_dim, (128, 64), activation)
    beta_hat_hidden_dims = tuple(
      terrain_policy_cfg.get("beta_hat_hidden_dims", (128, 64))
    )
    self.beta_hat_head = MLP(
      context_adapter_dim,
      self.dims.beta_dim,
      beta_hat_hidden_dims,
      activation,
    )

    self.u_dyn_adapter = MLP(
      shared_lstm_hidden_dim,
      u_adapter_dim,
      (128,),
      activation,
    )
    self.u_dyn_head = MLP(u_adapter_dim, self.dims.u_dyn_dim, (64,), activation)
    self.u_dyn_norm = nn.LayerNorm(self.dims.u_dyn_dim)
    self.u_ssl_adapter = MLP(
      shared_lstm_hidden_dim,
      u_adapter_dim,
      (128,),
      activation,
    )
    self.u_ssl_head = MLP(u_adapter_dim, self.dims.u_ssl_dim, (64,), activation)
    self.u_ssl_norm = nn.LayerNorm(self.dims.u_ssl_dim)
    self.target_shared_lstm = nn.LSTM(
      input_size=self.dims.obs_u_dim,
      hidden_size=shared_lstm_hidden_dim,
      batch_first=True,
    )
    self.target_u_ssl_adapter = MLP(
      shared_lstm_hidden_dim,
      u_adapter_dim,
      (128,),
      activation,
    )
    self.target_u_ssl_head = MLP(u_adapter_dim, self.dims.u_ssl_dim, (64,), activation)
    self.target_u_ssl_norm = nn.LayerNorm(self.dims.u_ssl_dim)
    self.obs_dynamics_encoder = MLP(
      self.dims.obs_dyn_dim,
      self.dims.obs_enc_dim,
      (128, 64),
      activation,
    )
    self.target_obs_dynamics_encoder = MLP(
      self.dims.obs_dyn_dim,
      self.dims.obs_enc_dim,
      (128, 64),
      activation,
    )
    byol_proj_dim = int(terrain_policy_cfg.get("byol_proj_dim", 64))
    self.online_projector = MLP(self.dims.u_ssl_dim, byol_proj_dim, (128,), activation)
    self.online_predictor = MLP(byol_proj_dim, byol_proj_dim, (128,), activation)
    self.target_projector = MLP(self.dims.u_ssl_dim, byol_proj_dim, (128,), activation)
    next_predictor_hidden_dims = tuple(
      terrain_policy_cfg.get("next_predictor_hidden_dims", (256, 128))
    )
    self.next_predictor = MLP(
      self.dims.u_dyn_dim + self.dims.obs_enc_dim + output_dim,
      self.dims.obs_enc_dim,
      next_predictor_hidden_dims,
      activation,
    )

    gate_hidden_dims = tuple(terrain_policy_cfg.get("gate_hidden_dims", (128, 128)))
    expert_hidden_dims = tuple(
      terrain_policy_cfg.get("expert_hidden_dims", hidden_dims)
    )
    if self.context_u_routing == "separated":
      gate_env_input_dim = self.dims.context_dim + self.dims.command_dim
      policy_dyn_dim = (
        self.dims.obs_enc_dim if self.use_obs_dyn_encoder_in_policy else 0
      )
      expert_input_dim = (
        self.dims.obs_u_dim
        + policy_dyn_dim
        + self.dims.context_dim
        + self.dims.u_dim
        + self.dims.command_dim
      )
      film_condition_dim = (
        self.dims.beta_embed_dim + self.dims.u_dim + self.dims.command_dim
      )
    else:
      gate_env_input_dim = (
        self.dims.context_dim + self.dims.u_dim + self.dims.command_dim
      )
      expert_input_dim = self.dims.actor_input_dim
      film_condition_dim = self.dims.film_condition_dim
    self.expert_input_dim = expert_input_dim
    self.film_condition_dim = film_condition_dim
    self.beta_embedding = nn.Embedding(self.dims.beta_dim, self.dims.beta_embed_dim)
    self.unknown_beta_embedding = nn.Parameter(torch.zeros(self.dims.beta_embed_dim))
    self.gate_beta = MLP(
      self.dims.beta_embed_dim,
      self.num_experts,
      gate_hidden_dims,
      activation,
    )
    self.gate_env = MLP(
      gate_env_input_dim,
      self.num_experts,
      gate_hidden_dims,
      activation,
    )
    residual_cfg = terrain_policy_cfg.get("residual_moe", {})
    self.residual_moe_enabled = bool(residual_cfg.get("enabled", True))
    self.residual_scale = float(residual_cfg.get("scale", 0.5))
    self.base_input_mode = str(residual_cfg.get("base_input", "policy_state_command"))
    if self.base_input_mode == "current_command":
      base_input_dim = self.dims.one_step_obs_dim + self.dims.command_dim
    elif self.base_input_mode == "current":
      base_input_dim = self.dims.one_step_obs_dim
    elif self.base_input_mode == "policy_state_command":
      base_input_dim = self.dims.obs_u_dim + self.dims.command_dim
    elif self.base_input_mode == "policy_state":
      base_input_dim = self.dims.obs_u_dim
    else:
      raise ValueError(f"Unsupported residual base_input: {self.base_input_mode!r}")
    self.base_policy = MLP(
      base_input_dim,
      output_dim,
      tuple(residual_cfg.get("base_hidden_dims", (256, 128))),
      activation,
    )
    self.experts = nn.ModuleList(
      _FiLMExpert(
        input_dim=expert_input_dim,
        condition_dim=film_condition_dim,
        output_dim=output_dim,
        hidden_dims=expert_hidden_dims,
        activation=activation,
      )
      for _ in range(self.num_experts)
    )
    self._copy_online_modules_to_targets()
    self._freeze_target_modules()

  def _target_modules(self) -> tuple[nn.Module, ...]:
    return (
      self.target_shared_lstm,
      self.target_u_ssl_adapter,
      self.target_u_ssl_head,
      self.target_u_ssl_norm,
      self.target_obs_dynamics_encoder,
      self.target_projector,
    )

  def _online_target_pairs(self) -> tuple[tuple[nn.Module, nn.Module], ...]:
    return (
      (self.shared_lstm, self.target_shared_lstm),
      (self.u_ssl_adapter, self.target_u_ssl_adapter),
      (self.u_ssl_head, self.target_u_ssl_head),
      (self.u_ssl_norm, self.target_u_ssl_norm),
      (self.obs_dynamics_encoder, self.target_obs_dynamics_encoder),
      (self.online_projector, self.target_projector),
    )

  def _copy_online_modules_to_targets(self) -> None:
    for online, target in self._online_target_pairs():
      target.load_state_dict(online.state_dict())

  def _freeze_target_modules(self) -> None:
    for module in self._target_modules():
      module.eval()
      for param in module.parameters():
        param.requires_grad = False

  def ema_update(self, tau: float) -> None:
    with torch.no_grad():
      for online, target in self._online_target_pairs():
        for online_param, target_param in zip(
          online.parameters(),
          target.parameters(),
          strict=True,
        ):
          target_param.data.mul_(tau).add_(online_param.data, alpha=1.0 - tau)
        for online_buf, target_buf in zip(
          online.buffers(),
          target.buffers(),
          strict=True,
        ):
          target_buf.data.copy_(online_buf.data)

  def _reshape_history(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    full_history_dim = self.dims.history_len * self.dims.one_step_obs_dim
    if latent.shape[-1] == full_history_dim:
      history = latent.view(
        latent.shape[0],
        self.dims.history_len,
        self.dims.one_step_obs_dim,
      )
      return history, history[:, -1]
    if latent.shape[-1] == self.dims.one_step_obs_dim:
      current = latent
      history = current.unsqueeze(1).expand(-1, self.dims.history_len, -1)
      return history.contiguous(), current
    raise ValueError(
      "Terrain actor expected policy obs width "
      f"{self.dims.one_step_obs_dim} or {full_history_dim}, got {latent.shape[-1]}."
    )

  def _select_history_u(self, history: torch.Tensor) -> torch.Tensor:
    return _slice_tensor(history, self.slices.get("obs_u"), name="obs_u")

  def _select_policy_state(self, current: torch.Tensor) -> torch.Tensor:
    state_spec = self.slices.get("policy_state", self.slices.get("obs_u"))
    return _slice_tensor(current, state_spec, name="policy_state")

  def _select_obs_dyn(self, current: torch.Tensor) -> torch.Tensor:
    return _slice_tensor(current, self.slices.get("obs_dyn"), name="obs_dyn")

  def _select_command(self, current: torch.Tensor) -> torch.Tensor:
    return _slice_tensor(current, self.slices.get("command"), name="command")

  def _select_beta_id(self, current: torch.Tensor) -> torch.Tensor:
    beta = _slice_tensor(current, self.slices.get("beta"), name="beta")
    if beta.shape[-1] == 1:
      return beta.squeeze(-1).round().long()
    return torch.argmax(beta, dim=-1)

  def _split_targets(
    self, critic_obs: torch.Tensor | None
  ) -> dict[str, torch.Tensor] | None:
    if critic_obs is None:
      return None
    return {
      "z1": _slice_tensor(critic_obs, self.slices.get("z1_target"), name="z1_target"),
      "z2": _slice_tensor(critic_obs, self.slices.get("z2_target"), name="z2_target"),
      "z3": _slice_tensor(critic_obs, self.slices.get("z3_target"), name="z3_target"),
      "b": _slice_tensor(critic_obs, self.slices.get("b_target"), name="b_target"),
    }

  def _target_context(self, critic_obs: torch.Tensor | None) -> torch.Tensor | None:
    targets = self._split_targets(critic_obs)
    if targets is None:
      return None
    return torch.cat(
      (targets["z1"], targets["z2"], targets["z3"], targets["b"]),
      dim=-1,
    )

  def _encode_shared(self, history_u: torch.Tensor) -> torch.Tensor:
    shared_out, _ = self.shared_lstm(history_u)
    return shared_out[:, -1]

  def _context_from_shared(
    self,
    shared_hidden: torch.Tensor,
  ) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
  ]:
    context_hidden = self.context_adapter(shared_hidden)
    z1_hat = self.z1_head(context_hidden)
    z2_hat = self.z2_head(context_hidden)
    z3_hat = self.z3_head(context_hidden)
    b_hat = self.b_head(context_hidden)
    context = torch.cat((z1_hat, z2_hat, z3_hat, b_hat), dim=-1)
    return context, context_hidden, z1_hat, z2_hat, z3_hat, b_hat

  def _u_from_shared(
    self,
    shared_hidden: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    u_dyn_hidden = self.u_dyn_adapter(shared_hidden)
    u_ssl_hidden = self.u_ssl_adapter(shared_hidden)
    u_dyn = self.u_dyn_norm(self.u_dyn_head(u_dyn_hidden))
    u_ssl = self.u_ssl_norm(self.u_ssl_head(u_ssl_hidden))
    return torch.cat((u_dyn, u_ssl), dim=-1), u_dyn, u_ssl, u_dyn_hidden, u_ssl_hidden

  def _encode_u_ssl(self, history_u: torch.Tensor) -> torch.Tensor:
    shared_hidden = self._encode_shared(history_u)
    u_ssl_hidden = self.u_ssl_adapter(shared_hidden)
    return self.u_ssl_norm(self.u_ssl_head(u_ssl_hidden))

  def _target_encode_u_ssl(self, history_u: torch.Tensor) -> torch.Tensor:
    shared_out, _ = self.target_shared_lstm(history_u)
    u_hidden = self.target_u_ssl_adapter(shared_out[:, -1])
    return self.target_u_ssl_norm(self.target_u_ssl_head(u_hidden))

  def _policy_beta_embed(
    self,
    beta_embed: torch.Tensor,
    *,
    beta_hat_logits: torch.Tensor | None = None,
    beta_source: str = "observation",
    force_unknown: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if force_unknown or beta_source == "unknown":
      unknown = self.unknown_beta_embedding.unsqueeze(0).expand_as(beta_embed)
      keep_fraction = torch.zeros((), dtype=beta_embed.dtype, device=beta_embed.device)
      return unknown, keep_fraction
    if beta_source == "estimated":
      if beta_hat_logits is None:
        raise ValueError("beta_source='estimated' requires beta_hat_logits.")
      beta_hat_prob = torch.softmax(beta_hat_logits, dim=-1)
      estimated_beta_embed = beta_hat_prob @ self.beta_embedding.weight
      keep_fraction = torch.ones((), dtype=beta_embed.dtype, device=beta_embed.device)
      return estimated_beta_embed, keep_fraction
    if beta_source != "observation":
      raise ValueError(f"Unsupported terrain beta_source: {beta_source!r}")
    if (
      not self.training or not torch.is_grad_enabled() or self.beta_dropout_prob <= 0.0
    ):
      keep_fraction = torch.ones((), dtype=beta_embed.dtype, device=beta_embed.device)
      return beta_embed, keep_fraction

    drop = (
      torch.rand(beta_embed.shape[0], 1, device=beta_embed.device)
      < self.beta_dropout_prob
    )
    unknown = self.unknown_beta_embedding.unsqueeze(0).expand_as(beta_embed)
    policy_beta_embed = torch.where(drop, unknown, beta_embed)
    keep_fraction = (~drop).to(beta_embed.dtype).mean()
    return policy_beta_embed, keep_fraction

  def _augment_history_u(self, history_u: torch.Tensor) -> torch.Tensor:
    out = history_u
    if self.byol_aug_noise_std > 0.0:
      out = out + torch.randn_like(out) * self.byol_aug_noise_std
    if self.byol_aug_dropout > 0.0:
      keep = torch.rand_like(out) > self.byol_aug_dropout
      out = out * keep.to(out.dtype)
    return out

  @staticmethod
  def _cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_n = F.normalize(pred, dim=-1)
    target_n = F.normalize(target.detach(), dim=-1)
    return 2.0 - 2.0 * (pred_n * target_n).sum(dim=-1).mean()

  def set_gate_temperature(self, temperature: float) -> None:
    self.gate_temperature = float(max(temperature, 1.0e-4))

  def set_residual_scale(self, scale: float) -> None:
    self.residual_scale = float(scale)

  def set_privileged_context_ratio(self, ratio: float) -> None:
    self.privileged_context_ratio = float(min(max(ratio, 0.0), 1.0))

  def _base_policy_input(
    self,
    current: torch.Tensor,
    command: torch.Tensor,
  ) -> torch.Tensor:
    if self.base_input_mode == "current_command":
      return torch.cat((current, command), dim=-1)
    if self.base_input_mode == "policy_state_command":
      return torch.cat((self._select_policy_state(current), command), dim=-1)
    if self.base_input_mode == "policy_state":
      return self._select_policy_state(current)
    return current

  def _gate_env_input(
    self,
    context: torch.Tensor,
    u: torch.Tensor,
    command: torch.Tensor,
  ) -> torch.Tensor:
    if self.context_u_routing == "separated":
      return torch.cat((context, command), dim=-1)
    return torch.cat((context, u, command), dim=-1)

  def _expert_input(
    self,
    current: torch.Tensor,
    beta_embed: torch.Tensor,
    command: torch.Tensor,
    context: torch.Tensor,
    u: torch.Tensor,
    obs_dyn: torch.Tensor,
  ) -> torch.Tensor:
    if self.context_u_routing == "separated":
      policy_state = self._select_policy_state(current)
      if self.use_obs_dyn_encoder_in_policy:
        return torch.cat((policy_state, obs_dyn, context, u, command), dim=-1)
      return torch.cat((policy_state, context, u, command), dim=-1)
    return torch.cat((current, beta_embed, command, context, u), dim=-1)

  def _film_condition(
    self,
    beta_embed: torch.Tensor,
    command: torch.Tensor,
    context: torch.Tensor,
    u: torch.Tensor,
  ) -> torch.Tensor:
    if self.context_u_routing == "separated":
      return torch.cat((beta_embed, u, command), dim=-1)
    return torch.cat((beta_embed, context, u, command), dim=-1)

  def _forward_impl(
    self,
    latent: torch.Tensor,
    *,
    critic_obs: torch.Tensor | None = None,
    beta_source: str = "observation",
    force_unknown_beta: bool = False,
  ) -> _TerrainBackboneOutput:
    history, current = self._reshape_history(latent)
    u_history = self._select_history_u(history)
    beta_id = torch.clamp(self._select_beta_id(current), 0, self.dims.beta_dim - 1)
    beta_embed = self.beta_embedding(beta_id)
    command = self._select_command(current)

    shared_hidden = self._encode_shared(u_history)
    context, context_features, z1_hat, z2_hat, z3_hat, b_hat = (
      self._context_from_shared(shared_hidden)
    )
    target_context = self._target_context(critic_obs)
    teacher_context_error = context.sum() * 0.0
    if target_context is not None:
      ratio_value = self.privileged_context_ratio
      teacher_context_error = F.mse_loss(context, target_context.detach())
      policy_context = (
        ratio_value * target_context.detach() + (1.0 - ratio_value) * context
      )
      privileged_context_available = torch.ones(
        (),
        dtype=context.dtype,
        device=context.device,
      )
    else:
      policy_context = context
      privileged_context_available = torch.zeros(
        (),
        dtype=context.dtype,
        device=context.device,
      )
    beta_hat_logits = self.beta_hat_head(context_features)
    policy_beta_embed, beta_keep_fraction = self._policy_beta_embed(
      beta_embed,
      beta_hat_logits=beta_hat_logits,
      beta_source=beta_source,
      force_unknown=force_unknown_beta,
    )
    u, u_dyn, u_ssl, u_dyn_features, u_ssl_features = self._u_from_shared(shared_hidden)
    obs_dyn = self.obs_dynamics_encoder(self._select_obs_dyn(current))

    env_gate_input = self._gate_env_input(policy_context, u, command)
    gate_logits = self.gate_beta(policy_beta_embed)
    if self.gate_env_alpha != 0.0:
      gate_logits = gate_logits + self.gate_env_alpha * self.gate_env(env_gate_input)
    gate_temperature = max(self.gate_temperature, 1.0e-4)
    gate = torch.softmax(gate_logits / gate_temperature, dim=-1)

    film_condition = self._film_condition(policy_beta_embed, command, policy_context, u)
    actor_input = self._expert_input(
      current,
      policy_beta_embed,
      command,
      policy_context,
      u,
      obs_dyn,
    )
    expert_outputs = torch.stack(
      [expert(actor_input, film_condition) for expert in self.experts],
      dim=1,
    )
    residual_mean = torch.sum(expert_outputs * gate.unsqueeze(-1), dim=1)
    if self.residual_moe_enabled:
      base_mean = self.base_policy(self._base_policy_input(current, command))
      mean = base_mean + self.residual_scale * residual_mean
    else:
      base_mean = torch.zeros_like(residual_mean)
      mean = residual_mean
    return _TerrainBackboneOutput(
      mean=mean,
      residual_mean=residual_mean,
      base_mean=base_mean,
      gate_logits=gate_logits,
      gate=gate,
      beta_id=beta_id,
      beta_hat_logits=beta_hat_logits,
      context=context,
      policy_context=policy_context,
      z1_hat=z1_hat,
      z2_hat=z2_hat,
      z3_hat=z3_hat,
      b_hat=b_hat,
      u_dyn=u_dyn,
      u_ssl=u_ssl,
      u=u,
      context_features=context_features,
      u_dyn_features=u_dyn_features,
      u_ssl_features=u_ssl_features,
      obs_dyn=obs_dyn,
      beta_keep_fraction=beta_keep_fraction,
      privileged_context_ratio=torch.as_tensor(
        self.privileged_context_ratio,
        dtype=context.dtype,
        device=context.device,
      ),
      privileged_context_available=privileged_context_available,
      teacher_context_error=teacher_context_error,
    )

  def forward(self, latent: torch.Tensor) -> torch.Tensor:
    return self._forward_impl(latent).mean

  def forward_with_context(
    self,
    latent: torch.Tensor,
    critic_obs: torch.Tensor | None,
  ) -> torch.Tensor:
    return self._forward_impl(latent, critic_obs=critic_obs).mean

  def forward_estimated_beta(self, latent: torch.Tensor) -> torch.Tensor:
    return self._forward_impl(latent, beta_source="estimated").mean

  def beta_hat_logits(self, latent: torch.Tensor) -> torch.Tensor:
    return self._forward_impl(latent).beta_hat_logits

  def beta_hat_prob(self, latent: torch.Tensor) -> torch.Tensor:
    return torch.softmax(self.beta_hat_logits(latent), dim=-1)

  def forward_with_aux(
    self,
    latent: torch.Tensor,
    critic_obs: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    out = self._forward_impl(latent, critic_obs=critic_obs)
    beta_hat_prob = torch.softmax(out.beta_hat_logits, dim=-1)
    beta_hat_confidence, beta_hat_id = torch.max(beta_hat_prob, dim=-1)
    return out.mean, {
      "estimator": torch.cat((out.z1_hat, out.z2_hat), dim=-1),
      "z1_hat": out.z1_hat,
      "z2_hat": out.z2_hat,
      "z3_hat": out.z3_hat,
      "b_hat": out.b_hat,
      "u_dyn": out.u_dyn,
      "u_ssl": out.u_ssl,
      "u": out.u,
      "context_features": out.context_features,
      "u_dyn_features": out.u_dyn_features,
      "u_ssl_features": out.u_ssl_features,
      "obs_dyn": out.obs_dyn,
      "context": out.context,
      "policy_context": out.policy_context,
      "beta_hat_logits": out.beta_hat_logits,
      "beta_hat_prob": beta_hat_prob,
      "beta_hat_id": beta_hat_id,
      "beta_hat_confidence": beta_hat_confidence,
      "privileged_context_ratio": out.privileged_context_ratio,
      "privileged_context_available": out.privileged_context_available,
      "teacher_context_error": out.teacher_context_error,
      "gate_logits": out.gate_logits,
      "gate": out.gate,
      "base_mean": out.base_mean,
      "residual_mean": out.residual_mean,
    }

  def gate_logits(self, latent: torch.Tensor) -> torch.Tensor:
    return self._forward_impl(latent).gate_logits

  def auxiliary_losses(
    self,
    *,
    obs_flat: torch.Tensor,
    next_obs_flat: torch.Tensor,
    critic_obs_flat: torch.Tensor | None,
    actions_flat: torch.Tensor,
    gate_prev: torch.Tensor | None = None,
    loss_scales: Mapping[str, float] | None = None,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    out = self._forward_impl(obs_flat, critic_obs=critic_obs_flat)
    history, current = self._reshape_history(obs_flat)
    next_history, next_current = self._reshape_history(next_obs_flat)
    del next_history
    history_u = self._select_history_u(history)
    targets = self._split_targets(critic_obs_flat)

    zero = obs_flat.sum() * 0.0
    loss_est = zero
    loss_est_z1 = zero
    loss_est_z2 = zero
    loss_est_z3 = zero
    loss_est_b = zero
    if targets is not None:
      loss_est_z1 = F.mse_loss(out.z1_hat, targets["z1"].detach())
      loss_est_z2 = F.mse_loss(out.z2_hat, targets["z2"].detach())
      loss_est_z3 = F.mse_loss(out.z3_hat, targets["z3"].detach())
      loss_est_b = F.mse_loss(out.b_hat, targets["b"].detach())
      loss_est = (
        float(self.estimator_loss_weights.get("z1", 1.0)) * loss_est_z1
        + float(self.estimator_loss_weights.get("z2", 1.0)) * loss_est_z2
        + float(self.estimator_loss_weights.get("z3", 1.0)) * loss_est_z3
        + float(self.estimator_loss_weights.get("b", 1.0)) * loss_est_b
      )

    aug1 = self._augment_history_u(history_u)
    aug2 = self._augment_history_u(history_u)
    u1 = self._encode_u_ssl(aug1)
    u2 = self._encode_u_ssl(aug2)
    pred1 = self.online_predictor(self.online_projector(u1))
    pred2 = self.online_predictor(self.online_projector(u2))
    with torch.no_grad():
      target1 = self.target_projector(self._target_encode_u_ssl(aug1))
      target2 = self.target_projector(self._target_encode_u_ssl(aug2))
    loss_byol = self._cosine_loss(pred1, target2) + self._cosine_loss(pred2, target1)

    enc_t = self.obs_dynamics_encoder(self._select_obs_dyn(current))
    with torch.no_grad():
      enc_tp1_target = self.target_obs_dynamics_encoder(
        self._select_obs_dyn(next_current)
      )
    enc_tp1_pred = self.next_predictor(
      torch.cat((out.u_dyn, enc_t, actions_flat.detach()), dim=-1)
    )
    loss_next = self._cosine_loss(enc_tp1_pred, enc_tp1_target)

    mean_gate = out.gate.mean(dim=0)
    uniform = torch.full_like(mean_gate, 1.0 / mean_gate.numel())
    loss_gate_balance = torch.sum(
      mean_gate * (torch.log(mean_gate + 1.0e-8) - torch.log(uniform))
    )
    loss_gate_beta_balance = zero
    active_beta_count = 0
    beta_gate_metrics: dict[str, torch.Tensor] = {}
    for beta_idx in range(self.dims.beta_dim):
      beta_mask = out.beta_id == beta_idx
      beta_fraction = beta_mask.float().mean()
      beta_gate_metrics[f"terrain/beta_{beta_idx}_frac"] = beta_fraction
      if bool(beta_mask.any().item()):
        beta_gate = out.gate[beta_mask].mean(dim=0)
        loss_gate_beta_balance = loss_gate_beta_balance + torch.sum(
          beta_gate * (torch.log(beta_gate + 1.0e-8) - torch.log(uniform))
        )
        active_beta_count += 1
        for expert_idx in range(out.gate.shape[-1]):
          beta_gate_metrics[f"terrain/beta_{beta_idx}_expert_{expert_idx}_mean"] = (
            beta_gate[expert_idx]
          )
      else:
        for expert_idx in range(out.gate.shape[-1]):
          beta_gate_metrics[f"terrain/beta_{beta_idx}_expert_{expert_idx}_mean"] = zero
    if active_beta_count > 0:
      loss_gate_beta_balance = loss_gate_beta_balance / active_beta_count
    gate_entropy = -(out.gate * torch.log(out.gate + 1.0e-8)).sum(dim=-1).mean()
    loss_gate_entropy = -gate_entropy
    loss_gate_smooth = (
      F.mse_loss(out.gate, gate_prev.detach()) if gate_prev is not None else zero
    )
    scale_gate_balance = float((loss_scales or {}).get("gate_balance", 1.0))
    scale_gate_beta_balance = float((loss_scales or {}).get("gate_beta_balance", 1.0))
    loss_gate = (
      scale_gate_balance
      * float(self.loss_weights.get("gate_balance", 0.01))
      * loss_gate_balance
      + scale_gate_beta_balance
      * float(self.loss_weights.get("gate_beta_balance", 0.01))
      * loss_gate_beta_balance
      + float(self.loss_weights.get("gate_entropy", 0.005)) * loss_gate_entropy
      + float(self.loss_weights.get("gate_smooth", 0.0)) * loss_gate_smooth
    )
    loss_u_reg = 0.5 * (out.u_dyn.pow(2).mean() + out.u_ssl.pow(2).mean())
    loss_context_u_dyn_decorr, context_u_dyn_corr_abs = _cross_correlation_stats(
      out.context_features,
      out.u_dyn_features,
    )
    loss_context_u_ssl_decorr, context_u_ssl_corr_abs = _cross_correlation_stats(
      out.context_features,
      out.u_ssl_features,
    )
    loss_u_dyn_ssl_decorr, u_dyn_ssl_corr_abs = _cross_correlation_stats(
      out.u_dyn_features,
      out.u_ssl_features,
    )
    loss_context_u_decorr = (
      loss_context_u_dyn_decorr + loss_context_u_ssl_decorr + loss_u_dyn_ssl_decorr
    ) / 3.0
    unknown_beta_out = self._forward_impl(
      obs_flat,
      critic_obs=critic_obs_flat,
      force_unknown_beta=True,
    )
    loss_beta_consistency = F.mse_loss(
      out.residual_mean, unknown_beta_out.residual_mean
    )
    loss_beta_hat = F.cross_entropy(out.beta_hat_logits, out.beta_id)
    beta_hat_prob = torch.softmax(out.beta_hat_logits, dim=-1)
    beta_hat_confidence, beta_hat_id = torch.max(beta_hat_prob, dim=-1)
    beta_hat_acc = (beta_hat_id == out.beta_id).to(obs_flat.dtype).mean()
    beta_hat_entropy = _safe_entropy(beta_hat_prob, dim=-1).mean()

    scale_est = float((loss_scales or {}).get("est", 1.0))
    scale_byol = float((loss_scales or {}).get("byol", 1.0))
    scale_next = float((loss_scales or {}).get("next", 1.0))
    scale_gate = float((loss_scales or {}).get("gate", 1.0))
    scale_context_u_decorr = float((loss_scales or {}).get("context_u_decorr", 1.0))
    scale_beta_consistency = float((loss_scales or {}).get("beta_consistency", 1.0))
    scale_beta_hat = float((loss_scales or {}).get("beta_hat", 1.0))
    scale_u_reg = float((loss_scales or {}).get("u_reg", 1.0))
    weighted = (
      scale_est * float(self.loss_weights.get("est", 1.0)) * loss_est
      + scale_byol * float(self.loss_weights.get("byol", 0.02)) * loss_byol
      + scale_next * float(self.loss_weights.get("next", 0.02)) * loss_next
      + scale_gate * float(self.loss_weights.get("gate", 1.0)) * loss_gate
      + scale_context_u_decorr
      * float(self.loss_weights.get("context_u_decorr", 0.0))
      * loss_context_u_decorr
      + scale_beta_consistency
      * float(self.loss_weights.get("beta_consistency", 0.0))
      * loss_beta_consistency
      + scale_beta_hat * float(self.loss_weights.get("beta_hat", 0.1)) * loss_beta_hat
      + scale_u_reg * float(self.loss_weights.get("u_reg", 1.0e-4)) * loss_u_reg
    )

    metrics = {
      "aux/est": loss_est,
      "aux/byol": loss_byol,
      "aux/next": loss_next,
      "aux/gate": loss_gate,
      "aux/gate_balance": loss_gate_balance,
      "aux/gate_beta_balance": loss_gate_beta_balance,
      "aux/gate_entropy_loss": loss_gate_entropy,
      "aux/gate_smooth": loss_gate_smooth,
      "aux/gate_entropy": gate_entropy,
      "aux/u_reg": loss_u_reg,
      "aux/context_u_decorr": loss_context_u_decorr,
      "aux/context_u_dyn_decorr": loss_context_u_dyn_decorr,
      "aux/context_u_ssl_decorr": loss_context_u_ssl_decorr,
      "aux/u_dyn_ssl_decorr": loss_u_dyn_ssl_decorr,
      "aux/beta_consistency": loss_beta_consistency,
      "aux/beta_hat": loss_beta_hat,
      "aux/weighted": weighted,
      "aux_scale/est": torch.as_tensor(scale_est, device=obs_flat.device),
      "aux_scale/byol": torch.as_tensor(scale_byol, device=obs_flat.device),
      "aux_scale/next": torch.as_tensor(scale_next, device=obs_flat.device),
      "aux_scale/gate": torch.as_tensor(scale_gate, device=obs_flat.device),
      "aux_scale/gate_balance": torch.as_tensor(
        scale_gate_balance,
        device=obs_flat.device,
      ),
      "aux_scale/gate_beta_balance": torch.as_tensor(
        scale_gate_beta_balance,
        device=obs_flat.device,
      ),
      "aux_scale/context_u_decorr": torch.as_tensor(
        scale_context_u_decorr,
        device=obs_flat.device,
      ),
      "aux_scale/beta_consistency": torch.as_tensor(
        scale_beta_consistency,
        device=obs_flat.device,
      ),
      "aux_scale/beta_hat": torch.as_tensor(scale_beta_hat, device=obs_flat.device),
      "aux_scale/u_reg": torch.as_tensor(scale_u_reg, device=obs_flat.device),
      "terrain/gate_entropy": gate_entropy,
      "terrain/gate_max_prob": out.gate.max(dim=-1).values.mean(),
      "terrain/gate_min_load": mean_gate.min(),
      "terrain/gate_max_load": mean_gate.max(),
      "terrain/gate_dead_expert_count": (mean_gate < self.dead_expert_threshold)
      .float()
      .sum(),
      "terrain/z1_hat_norm": _mean_l2_norm(out.z1_hat),
      "terrain/z2_hat_norm": _mean_l2_norm(out.z2_hat),
      "terrain/z3_hat_norm": _mean_l2_norm(out.z3_hat),
      "terrain/b_hat_norm": _mean_l2_norm(out.b_hat),
      "terrain/u_norm": _mean_l2_norm(out.u),
      "terrain/u_dyn_norm": _mean_l2_norm(out.u_dyn),
      "terrain/u_ssl_norm": _mean_l2_norm(out.u_ssl),
      "terrain/context_feature_norm": _mean_l2_norm(out.context_features),
      "terrain/policy_context_norm": _mean_l2_norm(out.policy_context),
      "terrain/u_dyn_feature_norm": _mean_l2_norm(out.u_dyn_features),
      "terrain/u_ssl_feature_norm": _mean_l2_norm(out.u_ssl_features),
      "terrain/privileged_context_ratio": out.privileged_context_ratio,
      "terrain/privileged_context_available": out.privileged_context_available,
      "terrain/teacher_context_mse": out.teacher_context_error,
      "terrain/context_u_corr_abs": (context_u_dyn_corr_abs + context_u_ssl_corr_abs)
      / 2.0,
      "terrain/context_u_dyn_corr_abs": context_u_dyn_corr_abs,
      "terrain/context_u_ssl_corr_abs": context_u_ssl_corr_abs,
      "terrain/u_dyn_ssl_corr_abs": u_dyn_ssl_corr_abs,
      "terrain/beta_keep_fraction": out.beta_keep_fraction,
      "terrain/beta_dropout_prob": torch.as_tensor(
        self.beta_dropout_prob,
        device=obs_flat.device,
      ),
      "terrain/beta_hat_acc": beta_hat_acc,
      "terrain/beta_hat_confidence": beta_hat_confidence.mean(),
      "terrain/beta_hat_entropy": beta_hat_entropy,
      "terrain/action_mean_abs": out.mean.abs().mean(),
      "terrain/base_action_norm": _mean_l2_norm(out.base_mean),
      "terrain/residual_action_norm": _mean_l2_norm(out.residual_mean),
      "terrain/residual_scale": torch.as_tensor(
        self.residual_scale,
        device=obs_flat.device,
      ),
      "terrain/gate_temperature": torch.as_tensor(
        self.gate_temperature,
        device=obs_flat.device,
      ),
    }
    metrics.update(beta_gate_metrics)
    metrics.update(
      _gate_specialization_metrics(out.gate, out.beta_id, self.dims.beta_dim)
    )
    for idx in range(out.gate.shape[-1]):
      metrics[f"terrain/gate_expert_{idx}_mean"] = out.gate[:, idx].mean()
    if targets is not None:
      metrics.update(
        {
          "terrain/est_z1_mse": loss_est_z1,
          "terrain/est_z2_mse": loss_est_z2,
          "terrain/est_z3_mse": loss_est_z3,
          "terrain/est_b_mse": loss_est_b,
        }
      )
    return weighted, _detach_metrics(metrics)


class TerrainActorModel(MLPModel):
  """Actor model with beta-conditioned expert structure.

  This implements the same public distribution API as RSL-RL's ``MLPModel``.
  The current forward path uses a gated mixture of FiLM-style experts over the
  history observation, while auxiliary heads expose the estimator/U/dynamics
  modules needed by ``TerrainPPO`` follow-up losses.
  """

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (256, 128, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict[str, Any] | None = None,
    terrain_policy: dict[str, Any] | None = None,
    cnn_cfg: dict[str, Any] | None = None,
  ) -> None:
    self.terrain_policy_cfg = terrain_policy or {}
    if not self.terrain_policy_cfg and cnn_cfg is not None:
      self.terrain_policy_cfg = cnn_cfg.get("terrain_policy", {})
    dims = self.terrain_policy_cfg.get("dims", {})

    super().__init__(
      obs=obs,
      obs_groups=obs_groups,
      obs_set=obs_set,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )

    latent_dim = self.obs_dim
    self.terrain_backbone = _TerrainActorBackbone(
      latent_dim=latent_dim,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      terrain_policy_cfg=self.terrain_policy_cfg,
    )
    self.mlp = self.terrain_backbone
    del dims

    if self.distribution is not None:
      self.distribution.init_mlp_weights(self.mlp)

  def _critic_obs_from_tensordict(self, obs: TensorDict) -> torch.Tensor | None:
    if "critic" not in obs.keys():
      return None
    return cast(torch.Tensor, obs["critic"])

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    obs = cast(TensorDict, unpad_trajectories(obs, masks)) if masks is not None else obs
    latent = self.get_latent(obs, masks=None, hidden_state=hidden_state)
    critic_obs = self._critic_obs_from_tensordict(obs)
    mlp_output = self.terrain_backbone.forward_with_context(latent, critic_obs)
    if self.distribution is not None:
      if stochastic_output:
        self.distribution.update(mlp_output)
        return self.distribution.sample()
      return self.distribution.deterministic_output(mlp_output)
    return mlp_output

  def auxiliary_outputs(self, obs: TensorDict) -> dict[str, torch.Tensor]:
    latent = self.get_latent(obs)
    _, aux_outputs = self.terrain_backbone.forward_with_aux(
      latent,
      critic_obs=self._critic_obs_from_tensordict(obs),
    )
    return aux_outputs

  def beta_hat_prob(self, obs: TensorDict) -> torch.Tensor:
    latent = self.get_latent(obs)
    return self.terrain_backbone.beta_hat_prob(latent)

  def auxiliary_losses(
    self,
    *,
    obs_flat: torch.Tensor,
    next_obs_flat: torch.Tensor,
    critic_obs_flat: torch.Tensor | None,
    actions_flat: torch.Tensor,
    gate_prev: torch.Tensor | None = None,
    loss_scales: Mapping[str, float] | None = None,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return self.terrain_backbone.auxiliary_losses(
      obs_flat=obs_flat,
      next_obs_flat=next_obs_flat,
      critic_obs_flat=critic_obs_flat,
      actions_flat=actions_flat,
      gate_prev=gate_prev,
      loss_scales=loss_scales,
    )

  def ema_update(self, tau: float) -> None:
    self.terrain_backbone.ema_update(tau)

  def set_gate_temperature(self, temperature: float) -> None:
    self.terrain_backbone.set_gate_temperature(temperature)

  def set_residual_scale(self, scale: float) -> None:
    self.terrain_backbone.set_residual_scale(scale)

  def set_privileged_context_ratio(self, ratio: float) -> None:
    self.terrain_backbone.set_privileged_context_ratio(ratio)

  def as_jit(self) -> _TerrainInferenceModule:
    return _TerrainInferenceModule(self)

  def as_onnx(self, verbose: bool) -> _TerrainInferenceModule:
    del verbose
    return _TerrainInferenceModule(self)


class _TerrainInferenceModule(nn.Module):
  """Export wrapper for deterministic terrain actor inference."""

  is_recurrent: bool = False

  def __init__(self, model: TerrainActorModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.backbone = copy.deepcopy(model.terrain_backbone)
    self.backbone.set_privileged_context_ratio(0.0)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self.input_size = model.obs_dim
    self.eval()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.obs_normalizer(x)
    return self.deterministic_output(self.backbone(x))

  def forward_estimated_beta(self, x: torch.Tensor) -> torch.Tensor:
    x = self.obs_normalizer(x)
    return self.deterministic_output(self.backbone.forward_estimated_beta(x))

  def beta_hat_prob(self, x: torch.Tensor) -> torch.Tensor:
    x = self.obs_normalizer(x)
    return self.backbone.beta_hat_prob(x)

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    return (torch.zeros(1, self.input_size),)

  @property
  def input_names(self) -> list[str]:
    return ["obs"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]


class TerrainCriticModel(nn.Module):
  """Critic model for terrain-conditioned privileged observations."""

  is_recurrent: bool = False

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict[str, Any] | None = None,
    terrain_policy: dict[str, Any] | None = None,
    cnn_cfg: dict[str, Any] | None = None,
  ) -> None:
    del distribution_cfg
    super().__init__()
    terrain_policy_cfg = terrain_policy or {}
    if not terrain_policy_cfg and cnn_cfg is not None:
      terrain_policy_cfg = cnn_cfg.get("terrain_policy", {})
    dims_cfg = terrain_policy_cfg.get("dims", {})
    self.policy_obs_dim = int(
      terrain_policy_cfg.get(
        "policy_obs_dim",
        int(dims_cfg.get("one_step_obs_dim", obs["actor"].shape[-1]))
        * int(dims_cfg.get("history_len", 1)),
      )
    )
    z1_dim = int(dims_cfg.get("z1_dim", 8))
    z2_dim = int(dims_cfg.get("z2_dim", 8))
    z3_dim = int(dims_cfg.get("z3_dim", 16))
    b_dim = int(dims_cfg.get("b_dim", 3))
    self.target_context_dim = z1_dim + z2_dim + z3_dim + b_dim
    self.critic_mode = str(terrain_policy_cfg.get("critic_mode", "full_privileged"))
    if self.critic_mode not in {"full_privileged", "target_context"}:
      raise ValueError(f"Unsupported terrain critic_mode: {self.critic_mode!r}")
    self.critic_obs_dim = int(obs["critic"].shape[-1]) if "critic" in obs.keys() else 0
    self.slices = terrain_policy_cfg.get("slices", {})
    self.obs_groups = obs_groups[obs_set]
    self.obs_normalization = obs_normalization
    self.obs_normalizer: nn.Module
    if obs_normalization:
      from rsl_rl.modules import EmpiricalNormalization

      self.obs_normalizer = EmpiricalNormalization(self.policy_obs_dim)
    else:
      self.obs_normalizer = nn.Identity()
    if self.critic_mode == "full_privileged":
      self.input_dim = self.policy_obs_dim + self.critic_obs_dim
    else:
      self.input_dim = self.policy_obs_dim + self.target_context_dim
    self.mlp = MLP(self.input_dim, output_dim, hidden_dims, activation)

  def _target_context(
    self, critic_obs: torch.Tensor | None, policy: torch.Tensor
  ) -> torch.Tensor:
    if critic_obs is None:
      return torch.zeros(
        policy.shape[0],
        self.target_context_dim,
        dtype=policy.dtype,
        device=policy.device,
      )
    return torch.cat(
      (
        _slice_tensor(critic_obs, self.slices.get("z1_target"), name="z1_target"),
        _slice_tensor(critic_obs, self.slices.get("z2_target"), name="z2_target"),
        _slice_tensor(critic_obs, self.slices.get("z3_target"), name="z3_target"),
        _slice_tensor(critic_obs, self.slices.get("b_target"), name="b_target"),
      ),
      dim=-1,
    )

  def _full_privileged_context(
    self,
    critic_obs: torch.Tensor | None,
    policy: torch.Tensor,
  ) -> torch.Tensor:
    if critic_obs is None:
      return torch.zeros(
        policy.shape[0],
        self.critic_obs_dim,
        dtype=policy.dtype,
        device=policy.device,
      )
    if critic_obs.shape[-1] != self.critic_obs_dim:
      raise ValueError(
        "Terrain critic expected privileged width "
        f"{self.critic_obs_dim}, got {critic_obs.shape[-1]}."
      )
    return critic_obs

  def _split_obs(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor | None]:
    policy = cast(torch.Tensor, obs["actor"])
    critic_obs = cast(torch.Tensor | None, obs.get("critic"))
    return policy, critic_obs

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state=None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    del masks, hidden_state, stochastic_output
    policy, critic_obs = self._split_obs(obs)
    if policy.shape[-1] != self.policy_obs_dim:
      raise ValueError(
        "Terrain critic expected actor policy width "
        f"{self.policy_obs_dim}, got {policy.shape[-1]}."
      )
    policy = self.obs_normalizer(policy)
    if self.critic_mode == "full_privileged":
      critic_context = self._full_privileged_context(critic_obs, policy)
    else:
      critic_context = self._target_context(critic_obs, policy)
    return self.mlp(torch.cat((policy, critic_context), dim=-1))

  def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
    del dones, hidden_state

  def get_hidden_state(self):
    return None

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    del dones

  def update_normalization(self, obs: TensorDict) -> None:
    if self.obs_normalization:
      self.obs_normalizer.update(obs["actor"])  # type: ignore[attr-defined]
