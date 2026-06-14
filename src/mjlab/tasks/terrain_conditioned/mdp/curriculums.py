"""Curriculum terms for the Go2 terrain-conditioned task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from .commands import TerrainAwareVelocityCommandCfg
from .terrains import TERRAIN_BETA_NAMES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


@dataclass(frozen=True)
class VelocityRangeStage:
  """One staged command range for terrain-conditioned command curriculum."""

  step: int
  flat_lin_vel_x: tuple[float, float]
  flat_lin_vel_y: tuple[float, float]
  flat_ang_vel_z: tuple[float, float]
  nonflat_lin_vel_x: tuple[float, float]
  nonflat_lin_vel_y: tuple[float, float]
  nonflat_ang_vel_z: tuple[float, float]


@dataclass(frozen=True)
class WrenchStage:
  """One staged flat-terrain wrench curriculum point."""

  step: int
  force_range: tuple[float, float]
  torque_range: tuple[float, float]


_StageT = TypeVar("_StageT", VelocityRangeStage, WrenchStage)


def _stage_for_step(
  step_count: int,
  stages: list[_StageT],
) -> _StageT:
  if not stages:
    raise ValueError("Curriculum stages must not be empty.")
  active = stages[0]
  for stage in stages:
    if step_count >= stage.step:
      active = stage
  return active


def terrain_levels_conditioned(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  progress_success: float = 0.65,
  progress_failure: float = 0.35,
) -> dict[str, torch.Tensor]:
  """Advance terrain rows from episode progress and failure outcome."""
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  episode_steps = env.episode_length_buf[env_ids].float()
  has_episode = episode_steps > 0
  episode_time = torch.clamp(episode_steps * env.step_dt, min=env.step_dt)
  expected_distance = torch.norm(command[env_ids, :2], dim=1) * episode_time
  walked_distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )
  distance_ratio = walked_distance / torch.clamp(expected_distance, min=0.25)
  timeout = getattr(
    env,
    "reset_time_outs",
    torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
  )[env_ids]
  terminated = getattr(
    env,
    "reset_terminated",
    torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
  )[env_ids]

  moved_far = walked_distance > terrain_generator.size[0] * 0.45
  move_up = has_episode & timeout & ((distance_ratio > progress_success) | moved_far)
  move_down = has_episode & terminated
  move_down |= has_episode & (distance_ratio < progress_failure) & ~timeout
  move_down &= ~move_up

  terrain.update_env_origins(env_ids, move_up, move_down)

  levels = terrain.terrain_levels.float()
  terrain_types = terrain.terrain_types
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
    "move_up_frac": move_up.float().mean(),
    "move_down_frac": move_down.float().mean(),
    "distance_ratio": distance_ratio[has_episode].mean()
    if has_episode.any()
    else torch.tensor(0.0, device=env.device),
  }
  for index, name in enumerate(TERRAIN_BETA_NAMES):
    mask = terrain_types == index
    if mask.any():
      result[f"{name}_level"] = torch.mean(levels[mask])
      result[f"{name}_frac"] = mask.float().mean()
  return result


def terrain_conditioned_commands(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityRangeStage],
) -> dict[str, torch.Tensor]:
  """Apply staged flat/non-flat command ranges."""
  del env_ids
  command_term = env.command_manager.get_term(command_name)
  cfg = getattr(command_term, "cfg", None)
  if not isinstance(cfg, TerrainAwareVelocityCommandCfg):
    raise TypeError(
      "terrain_conditioned_commands requires TerrainAwareVelocityCommandCfg."
    )

  stage = _stage_for_step(env.common_step_counter, velocity_stages)
  cfg.flat_ranges = UniformVelocityCommandCfg.Ranges(
    lin_vel_x=stage.flat_lin_vel_x,
    lin_vel_y=stage.flat_lin_vel_y,
    ang_vel_z=stage.flat_ang_vel_z,
    heading=cfg.flat_ranges.heading,
  )
  cfg.nonflat_ranges = UniformVelocityCommandCfg.Ranges(
    lin_vel_x=stage.nonflat_lin_vel_x,
    lin_vel_y=stage.nonflat_lin_vel_y,
    ang_vel_z=stage.nonflat_ang_vel_z,
    heading=cfg.nonflat_ranges.heading,
  )
  cfg.ranges = cfg.nonflat_ranges
  return {
    "flat_lin_vel_x_max": torch.tensor(stage.flat_lin_vel_x[1]),
    "flat_lin_vel_y_max": torch.tensor(stage.flat_lin_vel_y[1]),
    "flat_ang_vel_z_max": torch.tensor(stage.flat_ang_vel_z[1]),
    "nonflat_lin_vel_x_max": torch.tensor(stage.nonflat_lin_vel_x[1]),
    "nonflat_lin_vel_y_max": torch.tensor(stage.nonflat_lin_vel_y[1]),
    "nonflat_ang_vel_z_max": torch.tensor(stage.nonflat_ang_vel_z[1]),
  }


def flat_wrench_disturbance(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  event_name: str,
  wrench_stages: list[WrenchStage],
) -> dict[str, torch.Tensor]:
  """Apply staged flat-only wrench ranges by editing the event config."""
  del env_ids
  stage = _stage_for_step(env.common_step_counter, wrench_stages)
  term_cfg = env.event_manager.get_term_cfg(event_name)
  term_cfg.params["force_range"] = stage.force_range
  term_cfg.params["torque_range"] = stage.torque_range
  return {
    "force_abs_max": torch.tensor(max(abs(v) for v in stage.force_range)),
    "torque_abs_max": torch.tensor(max(abs(v) for v in stage.torque_range)),
  }
