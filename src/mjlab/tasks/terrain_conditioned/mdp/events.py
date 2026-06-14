"""Task-specific event terms for terrain-conditioned locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.events import apply_body_impulse

from .terrains import TERRAIN_BETA_NAMES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.scene_entity_config import SceneEntityCfg


class flat_terrain_body_impulse(apply_body_impulse):
  """Apply transient wrench impulses only to environments spawned on flat terrain."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._env = env
    self._flat_terrain_index = TERRAIN_BETA_NAMES.index(
      cfg.params.get("terrain_name", "flat")
    )

  def _flat_mask(self) -> torch.Tensor:
    terrain = self._env.scene.terrain
    if terrain is None or not hasattr(terrain, "terrain_types"):
      return torch.zeros(self._num_envs, device=self._device, dtype=torch.bool)
    return terrain.terrain_types.to(dtype=torch.long) == self._flat_terrain_index

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    torque_range: tuple[float, float],
    duration_s: tuple[float, float],
    cooldown_s: tuple[float, float],
    asset_cfg: SceneEntityCfg,
    body_point_offset: tuple[float, float, float] | None = None,
    terrain_name: str = "flat",
  ) -> None:
    del terrain_name
    flat_mask = self._flat_mask()
    inactive_nonflat = (~flat_mask) & self._active
    if inactive_nonflat.any():
      inactive_ids = inactive_nonflat.nonzero(as_tuple=False).squeeze(-1)
      zeros = torch.zeros(
        (len(inactive_ids), self._num_bodies, 3),
        device=self._device,
      )
      self._asset.write_external_wrench_to_sim(
        zeros, zeros, env_ids=inactive_ids, body_ids=self._body_ids
      )
      self._active[inactive_ids] = False
      self._time_remaining[inactive_ids] = 0.0

    nonflat_ids = (~flat_mask).nonzero(as_tuple=False).squeeze(-1)
    self._interval_time_left[nonflat_ids] = self._sample_cooldown(len(nonflat_ids))
    super().__call__(
      env,
      env_ids,
      force_range=force_range,
      torque_range=torque_range,
      duration_s=duration_s,
      cooldown_s=cooldown_s,
      asset_cfg=asset_cfg,
      body_point_offset=body_point_offset,
    )
