"""Unitree Go2 terrain-conditioned environment configuration."""

import math

from mjlab.asset_zoo.robots import GO2_ACTION_SCALE, get_go2_robot_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.terrain_conditioned import mdp
from mjlab.tasks.terrain_conditioned.mdp.terrains import (
  make_terrain_conditioned_terrain_cfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

ACTOR_HISTORY_LEN = 8
CURRICULUM_MEDIUM_STEP = 300 * 24
CURRICULUM_HARD_STEP = 900 * 24


def _replace_observations(
  cfg: ManagerBasedRlEnvCfg,
  history_len: int,
  command_name: str,
  height_sensor_name: str,
  feet_contact_sensor_name: str,
  thigh_contact_sensor_name: str,
  shank_contact_sensor_name: str,
  trunk_contact_sensor_name: str,
  self_collision_sensor_name: str,
) -> None:
  actor_terms = {
    "policy": ObservationTermCfg(
      func=mdp.terrain_policy_frame,
      params={"command_name": command_name},
      history_length=history_len,
      flatten_history_dim=True,
    ),
  }
  critic_terms = {
    "critic_base": ObservationTermCfg(
      func=mdp.terrain_critic_base,
      params={"command_name": command_name},
    ),
    "height_scan": ObservationTermCfg(
      func=mdp.terrain_height_scan,
      params={"sensor_name": height_sensor_name},
    ),
    "z2_target": ObservationTermCfg(
      func=mdp.z2_target,
      params={"sensor_name": height_sensor_name, "z_dim": 8},
    ),
    "z3_target": ObservationTermCfg(
      func=mdp.z3_target,
      params={
        "z_dim": 24,
        "feet_sensor_name": feet_contact_sensor_name,
        "thigh_sensor_name": thigh_contact_sensor_name,
        "shank_sensor_name": shank_contact_sensor_name,
        "trunk_sensor_name": trunk_contact_sensor_name,
        "self_collision_sensor_name": self_collision_sensor_name,
      },
    ),
    "base_velocity_target": ObservationTermCfg(func=mdp.base_velocity_target),
  }
  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }


def unitree_go2_terrain_conditioned_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree Go2 terrain-conditioned locomotion configuration."""
  cfg = make_velocity_env_cfg()
  history_len = ACTOR_HISTORY_LEN

  cfg.decimation = 10
  cfg.sim.mujoco.timestep = 0.002
  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.mujoco.impratio = 10
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 80
  cfg.sim.njmax = 2000

  cfg.scene.entities = {"robot": get_go2_robot_cfg()}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = make_terrain_conditioned_terrain_cfg()
  cfg.scene.terrain.max_init_terrain_level = 1

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "base"
      sensor.debug_vis = False
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in ("FL", "FR", "RL", "RR")
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)
      sensor.debug_vis = False

  foot_geom_names = ("FL", "FR", "RL", "RR")
  thigh_geom_names = tuple(f"{leg}_thigh_geom" for leg in foot_geom_names)
  calf_geom_names = tuple(
    name
    for leg in foot_geom_names
    for name in (f"{leg}_calf_geom1", f"{leg}_calf_geom2")
  )
  base_geom_names = ("base1", "base2", "base3")

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=foot_geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  thigh_ground_cfg = ContactSensorCfg(
    name="thigh_ground_touch",
    primary=ContactMatch(mode="geom", pattern=thigh_geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  shank_ground_cfg = ContactSensorCfg(
    name="shank_ground_touch",
    primary=ContactMatch(mode="geom", pattern=calf_geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  trunk_ground_cfg = ContactSensorCfg(
    name="trunk_ground_touch",
    primary=ContactMatch(mode="geom", pattern=base_geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
    thigh_ground_cfg,
    shank_ground_cfg,
    trunk_ground_cfg,
  )

  _replace_observations(
    cfg,
    history_len=history_len,
    command_name="twist",
    height_sensor_name="terrain_scan",
    feet_contact_sensor_name=feet_ground_cfg.name,
    thigh_contact_sensor_name=thigh_ground_cfg.name,
    shank_contact_sensor_name=shank_ground_cfg.name,
    trunk_contact_sensor_name=trunk_ground_cfg.name,
    self_collision_sensor_name=self_collision_cfg.name,
  )

  cfg.commands["twist"] = mdp.TerrainAwareVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(10.0, 10.0),
    rel_standing_envs=0.1,
    rel_heading_envs=0.3,
    rel_forward_envs=0.0,
    heading_command=True,
    heading_control_stiffness=0.5,
    debug_vis=True,
    flat_ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.8, 1.0),
      lin_vel_y=(-0.6, 0.6),
      ang_vel_z=(-0.7, 0.7),
      heading=(-math.pi, math.pi),
    ),
    nonflat_ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.6, 0.8),
      lin_vel_y=(-0.4, 0.4),
      ang_vel_z=(-0.5, 0.5),
      heading=(-math.pi, math.pi),
    ),
  )
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = GO2_ACTION_SCALE

  cfg.viewer.body_name = "base"
  cfg.viewer.distance = 2.0
  cfg.viewer.elevation = -10.0

  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (0.01, 0.05),
    "yaw": (-math.pi, math.pi),
  }
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (-0.1, 0.1),
    "y": (-0.1, 0.1),
    "yaw": (-0.15, 0.15),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.03, 0.03)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.2, 0.2)
  cfg.events.pop("push_robot", None)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base",)

  del cfg.events["foot_friction"]
  cfg.events["foot_friction_slide"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geom_names),
      "operation": "abs",
      "axes": [0],
      "ranges": (0.3, 1.5),
      "shared_random": True,
    },
  )
  cfg.events["foot_friction_spin"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geom_names),
      "operation": "abs",
      "distribution": "log_uniform",
      "axes": [1],
      "ranges": (1e-4, 2e-2),
      "shared_random": True,
    },
  )
  cfg.events["foot_friction_roll"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geom_names),
      "operation": "abs",
      "distribution": "log_uniform",
      "axes": [2],
      "ranges": (1e-5, 5e-3),
      "shared_random": True,
    },
  )
  cfg.events["base_inertia"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
      "alpha_range": (-0.08, 0.08),
      "d_range": (-0.04, 0.04),
    },
  )
  cfg.events["joint_damping"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.joint_damping,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "scale",
      "ranges": (0.7, 1.5),
    },
  )
  cfg.events["joint_armature"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.joint_armature,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "scale",
      "ranges": (0.7, 1.5),
    },
  )
  cfg.events["joint_friction"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.joint_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "scale",
      "ranges": (0.5, 1.5),
    },
  )
  cfg.events["motor_pd_gains"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.pd_gains,
    params={
      "asset_cfg": SceneEntityCfg("robot", actuator_names=".*"),
      "operation": "scale",
      "kp_range": (0.85, 1.15),
      "kd_range": (0.85, 1.15),
    },
  )
  cfg.events["base_com"] = cfg.events.pop("base_com")
  cfg.events["flat_wrench_disturbance"] = EventTermCfg(
    mode="step",
    func=mdp.flat_terrain_body_impulse,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
      "force_range": (0.0, 0.0),
      "torque_range": (0.0, 0.0),
      "duration_s": (0.08, 0.16),
      "cooldown_s": (2.0, 4.0),
      "body_point_offset": (0.0, 0.0, 0.08),
      "terrain_name": "flat",
    },
  )

  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=mdp.terrain_levels_conditioned,
    params={"command_name": "twist"},
  )
  cfg.curriculum["command_vel"] = CurriculumTermCfg(
    func=mdp.terrain_conditioned_commands,
    params={
      "command_name": "twist",
      "velocity_stages": [
        mdp.VelocityRangeStage(
          step=0,
          flat_lin_vel_x=(-0.8, 1.0),
          flat_lin_vel_y=(-0.6, 0.6),
          flat_ang_vel_z=(-0.7, 0.7),
          nonflat_lin_vel_x=(-0.6, 0.8),
          nonflat_lin_vel_y=(-0.4, 0.4),
          nonflat_ang_vel_z=(-0.5, 0.5),
        ),
        mdp.VelocityRangeStage(
          step=CURRICULUM_MEDIUM_STEP,
          flat_lin_vel_x=(-1.4, 1.8),
          flat_lin_vel_y=(-1.0, 1.0),
          flat_ang_vel_z=(-1.4, 1.4),
          nonflat_lin_vel_x=(-0.9, 1.1),
          nonflat_lin_vel_y=(-0.6, 0.6),
          nonflat_ang_vel_z=(-0.8, 0.8),
        ),
        mdp.VelocityRangeStage(
          step=CURRICULUM_HARD_STEP,
          flat_lin_vel_x=(-2.2, 2.4),
          flat_lin_vel_y=(-1.4, 1.4),
          flat_ang_vel_z=(-2.2, 2.2),
          nonflat_lin_vel_x=(-1.2, 1.4),
          nonflat_lin_vel_y=(-0.8, 0.8),
          nonflat_ang_vel_z=(-1.2, 1.2),
        ),
      ],
    },
  )
  cfg.curriculum["flat_wrench_disturbance"] = CurriculumTermCfg(
    func=mdp.flat_wrench_disturbance,
    params={
      "event_name": "flat_wrench_disturbance",
      "wrench_stages": [
        mdp.WrenchStage(step=0, force_range=(0.0, 0.0), torque_range=(0.0, 0.0)),
        mdp.WrenchStage(
          step=CURRICULUM_MEDIUM_STEP,
          force_range=(-8.0, 8.0),
          torque_range=(-0.8, 0.8),
        ),
        mdp.WrenchStage(
          step=CURRICULUM_HARD_STEP,
          force_range=(-16.0, 16.0),
          torque_range=(-1.6, 1.6),
        ),
      ],
    },
  )

  cfg.rewards["pose"].params["std_standing"] = {
    r".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.05,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.1,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.3,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.6,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*(FR|FL|RR|RL)_(hip|thigh)_joint.*": 0.3,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.6,
  }
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("base",)
  cfg.rewards["upright"].params["terrain_sensor_names"] = ("terrain_scan",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base",)

  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = foot_geom_names

  cfg.rewards["body_ang_vel"].weight = 0.0
  cfg.rewards["angular_momentum"].weight = 0.0
  cfg.rewards["air_time"].weight = 0.0
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name},
  )
  cfg.rewards["shank_collision"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": shank_ground_cfg.name},
  )
  cfg.rewards["trunk_collision"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": trunk_ground_cfg.name},
  )

  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={"limit_angle": math.radians(60.0)},
  )
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": thigh_ground_cfg.name},
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("flat_wrench_disturbance", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events = {
      "randomize_terrain": EventTermCfg(
        func=envs_mdp.randomize_terrain,
        mode="reset",
        params={},
      ),
      **cfg.events,
    }

  return cfg
