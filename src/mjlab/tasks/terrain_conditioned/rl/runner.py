"""Runner for terrain-conditioned locomotion."""

import shutil
from pathlib import Path
from typing import Any, cast

import torch

from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.terrain_conditioned.rl.algorithm import TerrainPPO
from mjlab.tasks.terrain_conditioned.rl.models import TerrainActorModel


class TerrainConditionedOnPolicyRunner(MjlabOnPolicyRunner):
  """mjlab runner for terrain-conditioned policies."""

  def terrain_learning_phase(self) -> str:
    alg = cast(TerrainPPO, self.alg)
    return alg.checkpoint_phase()

  def save(self, path: str, infos: dict[str, Any] | None = None) -> None:
    phase = self.terrain_learning_phase()
    merged_infos = {
      **(infos or {}),
      "terrain_learning_phase": phase,
    }
    super().save(path, infos=merged_infos)

    source = Path(path)
    phase_path = source.parent / phase / source.name
    phase_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, phase_path)
    self._save_transfer_checkpoint(source, phase_path)

  def _save_transfer_checkpoint(self, source: Path, phase_path: Path) -> None:
    actor = cast(TerrainActorModel, self.alg.actor)
    backbone = actor.terrain_backbone
    transfer = {
      "format": "mjlab_terrain_transfer_v1",
      "iteration": self.current_learning_iteration,
      "phase": self.terrain_learning_phase(),
      "backbone": backbone.state_dict(),
      "representation": {
        "shared_lstm": backbone.shared_lstm.state_dict(),
        "context_adapter": backbone.context_adapter.state_dict(),
        "u_dyn_adapter": backbone.u_dyn_adapter.state_dict(),
        "u_ssl_adapter": backbone.u_ssl_adapter.state_dict(),
        "obs_dynamics_encoder": backbone.obs_dynamics_encoder.state_dict(),
        "height_map_encoder": backbone.height_map_encoder.state_dict(),
        "height_map_decoder": backbone.height_map_decoder.state_dict(),
        "z3_contact_encoder": backbone.z3_contact_encoder.state_dict(),
        "z3_contact_decoder": backbone.z3_contact_decoder.state_dict(),
      },
      "policy_head": {
        "base_policy": backbone.base_policy.state_dict(),
        "gate_beta": backbone.gate_beta.state_dict(),
        "gate_env": backbone.gate_env.state_dict(),
        "experts": [expert.state_dict() for expert in backbone.experts],
        "beta_embedding": backbone.beta_embedding.state_dict(),
        "unknown_beta_embedding": backbone.unknown_beta_embedding.detach().clone(),
      },
      "estimators": {
        "z2_head": backbone.z2_head.state_dict(),
        "z3_head": backbone.z3_head.state_dict(),
        "b_head": backbone.b_head.state_dict(),
        "beta_hat_head": backbone.beta_hat_head.state_dict(),
      },
      "ssl": {
        "u_ssl_head": backbone.u_ssl_head.state_dict(),
        "u_ssl_norm": backbone.u_ssl_norm.state_dict(),
        "online_projector": backbone.online_projector.state_dict(),
        "online_predictor": backbone.online_predictor.state_dict(),
      },
      "dynamics": {
        "u_dyn_head": backbone.u_dyn_head.state_dict(),
        "u_dyn_norm": backbone.u_dyn_norm.state_dict(),
        "next_predictor": backbone.next_predictor.state_dict(),
      },
      "distribution": actor.distribution.state_dict()
      if actor.distribution is not None
      else None,
      "obs_norm": actor.obs_normalizer.state_dict(),
      "config": dict(actor.terrain_policy_cfg),
    }
    transfer_path = source.with_name(f"transfer_{source.name}")
    torch.save(transfer, transfer_path)

    phase_transfer_path = phase_path.with_name(f"transfer_{phase_path.name}")
    shutil.copy2(transfer_path, phase_transfer_path)
