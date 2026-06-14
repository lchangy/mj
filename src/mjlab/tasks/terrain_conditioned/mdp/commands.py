"""Terrain-aware command terms for the Go2 terrain-conditioned task."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch

from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply, wrap_to_pi

from .terrains import TERRAIN_BETA_NAMES

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def _terrain_type_mask(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  terrain_name: str,
) -> torch.Tensor:
  terrain = env.scene.terrain
  if terrain is None or not hasattr(terrain, "terrain_types"):
    return torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  try:
    terrain_index = TERRAIN_BETA_NAMES.index(terrain_name)
  except ValueError as err:
    raise ValueError(f"Unknown terrain name {terrain_name!r}.") from err
  terrain_types = terrain.terrain_types[env_ids].to(dtype=torch.long)
  return terrain_types == terrain_index


class TerrainAwareVelocityCommand(UniformVelocityCommand):
  """Velocity command that samples harder commands on flat terrain."""

  @property
  def terrain_cfg(self) -> TerrainAwareVelocityCommandCfg:
    return cast(TerrainAwareVelocityCommandCfg, self.cfg)

  def _resample_from_ranges(
    self,
    env_ids: torch.Tensor,
    ranges: UniformVelocityCommandCfg.Ranges,
  ) -> None:
    if len(env_ids) == 0:
      return
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*ranges.lin_vel_y)
    self.vel_command_b[env_ids, 2] = r.uniform_(*ranges.ang_vel_z)
    cfg = self.terrain_cfg
    if cfg.heading_command:
      assert ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*ranges.heading)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    cfg = self.terrain_cfg
    flat_mask = _terrain_type_mask(self._env, env_ids, cfg.flat_terrain_name)
    flat_ids = env_ids[flat_mask]
    nonflat_ids = env_ids[~flat_mask]

    self._resample_from_ranges(nonflat_ids, cfg.nonflat_ranges)
    self._resample_from_ranges(flat_ids, cfg.flat_ranges)

    r = torch.empty(len(env_ids), device=self.device)
    if cfg.heading_command:
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= cfg.rel_heading_envs
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= cfg.rel_standing_envs

    self.is_world_env[env_ids] = r.uniform_(0.0, 1.0) <= cfg.rel_world_envs
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    self.is_forward_env[env_ids] = r.uniform_(0.0, 1.0) <= cfg.rel_forward_envs
    fwd_ids = env_ids[self.is_forward_env[env_ids]]
    if len(fwd_ids) > 0:
      self.vel_command_b[fwd_ids, 0] = (
        self.vel_command_b[fwd_ids, 0].abs().clamp(min=0.3)
      )
      self.vel_command_b[fwd_ids, 1] = 0.0
      self.vel_command_b[fwd_ids, 2] = 0.0

    init_vel_mask = r.uniform_(0.0, 1.0) < cfg.init_velocity_prob
    init_vel_env_ids = env_ids[init_vel_mask]
    if len(init_vel_env_ids) > 0:
      root_pos = self.robot.data.root_link_pos_w[init_vel_env_ids]
      root_quat = self.robot.data.root_link_quat_w[init_vel_env_ids]
      lin_vel_b = self.robot.data.root_link_lin_vel_b[init_vel_env_ids]
      lin_vel_b[:, :2] = self.vel_command_b[init_vel_env_ids, :2]
      root_lin_vel_w = quat_apply(root_quat, lin_vel_b)
      root_ang_vel_b = self.robot.data.root_link_ang_vel_b[init_vel_env_ids]
      root_ang_vel_b[:, 2] = self.vel_command_b[init_vel_env_ids, 2]
      root_state = torch.cat(
        [root_pos, root_quat, root_lin_vel_w, root_ang_vel_b], dim=-1
      )
      self.robot.write_root_state_to_sim(root_state, init_vel_env_ids)

  def _update_command(self) -> None:
    cfg = self.terrain_cfg
    if cfg.heading_command:
      self.heading_error = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
      env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
      if len(env_ids) > 0:
        flat_mask = _terrain_type_mask(self._env, env_ids, cfg.flat_terrain_name)
        flat_ids = env_ids[flat_mask]
        nonflat_ids = env_ids[~flat_mask]
        if len(nonflat_ids) > 0:
          self.vel_command_b[nonflat_ids, 2] = torch.clip(
            cfg.heading_control_stiffness * self.heading_error[nonflat_ids],
            min=cfg.nonflat_ranges.ang_vel_z[0],
            max=cfg.nonflat_ranges.ang_vel_z[1],
          )
        if len(flat_ids) > 0:
          self.vel_command_b[flat_ids, 2] = torch.clip(
            cfg.heading_control_stiffness * self.heading_error[flat_ids],
            min=cfg.flat_ranges.ang_vel_z[0],
            max=cfg.flat_ranges.ang_vel_z[1],
          )

    if self.is_world_env.any():
      w_ids = self.is_world_env.nonzero(as_tuple=False).flatten()
      heading = self.robot.data.heading_w[w_ids]
      cos_h = torch.cos(heading)
      sin_h = torch.sin(heading)
      vx_w = self.vel_command_w[w_ids, 0]
      vy_w = self.vel_command_w[w_ids, 1]
      self.vel_command_b[w_ids, 0] = cos_h * vx_w + sin_h * vy_w
      self.vel_command_b[w_ids, 1] = -sin_h * vx_w + cos_h * vy_w

    standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
    self.vel_command_b[standing_env_ids, :] = 0.0
    self.vel_command_w[standing_env_ids, :] = 0.0


@dataclass(kw_only=True)
class TerrainAwareVelocityCommandCfg(UniformVelocityCommandCfg):
  """Uniform velocity command with separate flat and non-flat ranges."""

  flat_ranges: UniformVelocityCommandCfg.Ranges
  nonflat_ranges: UniformVelocityCommandCfg.Ranges
  flat_terrain_name: str = "flat"
  ranges: UniformVelocityCommandCfg.Ranges = field(init=False)

  def __post_init__(self) -> None:
    self.ranges = self.nonflat_ranges
    super().__post_init__()

  def build(self, env: ManagerBasedRlEnv) -> TerrainAwareVelocityCommand:
    return TerrainAwareVelocityCommand(self, env)
