"""Observations for terrain-conditioned locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from mjlab.entity import Entity
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from .terrains import TERRAIN_BETA_IDS

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def terrain_beta(
  env: ManagerBasedRlEnv,
  beta_mode: str = "terrain_column",
  beta_dim: int = 4,
) -> torch.Tensor:
  """Terrain beta one-hot derived from terrain placement metadata."""
  beta_id = torch.full(
    (env.num_envs,), beta_dim - 1, dtype=torch.long, device=env.device
  )

  if beta_mode != "terrain_column":
    fixed_map = {"stairs": 0, "flat": 1, "slope": 2, "rough": 3}
    beta_id.fill_(fixed_map.get(beta_mode, beta_dim - 1))
    return F.one_hot(beta_id, num_classes=beta_dim).float()

  terrain = env.scene.terrain
  if terrain is None or not hasattr(terrain, "terrain_types"):
    return F.one_hot(beta_id, num_classes=beta_dim).float()

  col_to_beta = torch.tensor(TERRAIN_BETA_IDS, device=env.device, dtype=torch.long)
  terrain_types = terrain.terrain_types.to(dtype=torch.long)
  wrapped_cols = torch.remainder(terrain_types, len(TERRAIN_BETA_IDS))
  beta_id = col_to_beta[wrapped_cols]
  return F.one_hot(beta_id, num_classes=beta_dim).float()


def terrain_policy_frame(
  env: ManagerBasedRlEnv,
  command_name: str,
  beta_mode: str = "terrain_column",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """One-step terrain-conditioned actor observation frame.

  Layout matches the UniLab contract:
  ang_vel(3), gravity(3), command(3), beta(4), q_rel(12), qd_rel(12), action(12).
  """
  asset: Entity = env.scene[asset_cfg.name]
  joint_ids = asset_cfg.joint_ids
  default_joint_pos = asset.data.default_joint_pos
  default_joint_vel = asset.data.default_joint_vel
  assert default_joint_pos is not None
  assert default_joint_vel is not None

  ang_vel = asset.data.root_link_ang_vel_b * 0.25
  gravity = asset.data.projected_gravity_b
  command = envs_mdp.generated_commands(env, command_name)
  beta = terrain_beta(env, beta_mode=beta_mode)
  joint_pos = asset.data.joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]
  joint_vel = (
    asset.data.joint_vel[:, joint_ids] - default_joint_vel[:, joint_ids]
  ) * 0.05
  action = envs_mdp.last_action(env)
  return torch.cat(
    (ang_vel, gravity, command, beta, joint_pos, joint_vel, action), dim=-1
  )


def terrain_height_scan(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  vertical_offset: float = 0.5,
  scale: float = 5.0,
) -> torch.Tensor:
  """Clipped, scaled height scan matching the UniLab Go2 rough format."""
  scan = envs_mdp.height_scan(env, sensor_name=sensor_name, offset=vertical_offset)
  return torch.clamp(scan, -1.0, 1.0) * scale


def _safe_contact_terms(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  found = sensor.data.found
  force = sensor.data.force
  if found is None:
    contact = torch.zeros(env.num_envs, 4, device=env.device)
  else:
    contact = (found.reshape(env.num_envs, -1)[:, :4] > 0).float()
  if force is None:
    force_z = torch.zeros(env.num_envs, 4, device=env.device)
  else:
    force_z = force.reshape(env.num_envs, -1, 3)[:, :4, 2]
  slip_speed = torch.zeros(env.num_envs, 4, device=env.device)
  return contact, force_z, slip_speed


def terrain_critic_base(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Base privileged critic frame before height scan and auxiliary targets."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_ids = asset_cfg.joint_ids
  default_joint_pos = asset.data.default_joint_pos
  default_joint_vel = asset.data.default_joint_vel
  assert default_joint_pos is not None
  assert default_joint_vel is not None

  lin_vel = asset.data.root_link_lin_vel_b
  ang_vel = asset.data.root_link_ang_vel_b
  gravity = asset.data.projected_gravity_b
  command = envs_mdp.generated_commands(env, command_name)
  joint_pos = asset.data.joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]
  joint_vel = asset.data.joint_vel[:, joint_ids] - default_joint_vel[:, joint_ids]
  action = envs_mdp.last_action(env)
  return torch.cat(
    (lin_vel, ang_vel, gravity, command, joint_pos, joint_vel, action), dim=-1
  )


def z1_target(
  env: ManagerBasedRlEnv,
  z_dim: int = 8,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Estimator target with base velocity and mean absolute joint torque."""
  asset: Entity = env.scene[asset_cfg.name]
  target = torch.zeros(env.num_envs, z_dim, device=env.device)
  width = min(3, z_dim)
  target[:, :width] = asset.data.root_link_lin_vel_b[:, :width]
  if z_dim > 3:
    torque = asset.data.joint_effort_target[:, asset_cfg.joint_ids]
    target[:, 3] = torch.mean(torch.abs(torque), dim=-1)
  return target


def z2_target(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  z_dim: int = 8,
) -> torch.Tensor:
  """Terrain target based on height-scan summary statistics."""
  scan = terrain_height_scan(env, sensor_name)
  target = torch.zeros(env.num_envs, z_dim, device=env.device)
  if scan.shape[-1] == 0:
    return target
  stats = torch.stack(
    (
      torch.mean(scan, dim=-1),
      torch.std(scan, dim=-1, unbiased=False),
      torch.min(scan, dim=-1).values,
      torch.max(scan, dim=-1).values,
    ),
    dim=-1,
  )
  width = min(z_dim, stats.shape[-1])
  target[:, :width] = stats[:, :width]
  if z_dim > width:
    copy_width = min(z_dim - width, scan.shape[-1])
    target[:, width : width + copy_width] = scan[:, :copy_width]
  return target


def z3_target(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  z_dim: int = 16,
) -> torch.Tensor:
  """Contact target with contact flags, vertical forces, and slip placeholders."""
  target = torch.zeros(env.num_envs, z_dim, device=env.device)
  contact, force_z, slip_speed = _safe_contact_terms(env, sensor_name)
  tokens = torch.cat((contact, force_z, slip_speed), dim=-1)
  width = min(z_dim, tokens.shape[-1])
  target[:, :width] = tokens[:, :width]
  return target


def base_velocity_target(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_lin_vel_b
