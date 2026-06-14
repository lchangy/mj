"""Unitree Go2 constants."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

GO2_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_go2" / "xmls" / "go2.xml"
)
assert GO2_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(GO2_XML))


##
# Initial state.
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.42),
  joint_pos={
    ".*_hip_joint": 0.0,
    ".*_thigh_joint": 0.8,
    ".*_calf_joint": -1.5,
    ".*R_hip_joint": -0.1,
    ".*L_hip_joint": 0.1,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

_foot_regex = "^[FR][LR]$"

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(
    "base.*",
    ".*_hip_geom",
    ".*_thigh_geom",
    ".*_calf_geom.*",
    _foot_regex,
  ),
  solref=(0.01, 1),
  condim={_foot_regex: 6, ".*": 1},
  priority={_foot_regex: 1},
  friction={_foot_regex: (0.6, 0.02, 0.01)},
  margin=0.0,
)

##
# Actuation.
##

GO2_XML_ACTUATOR_CFG = XmlActuatorCfg(target_names_expr=(".*_joint",))

GO2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(GO2_XML_ACTUATOR_CFG,),
  soft_joint_pos_limit_factor=0.9,
)

GO2_ACTION_SCALE: dict[str, float] = {
  ".*_hip_joint": 0.125,
  ".*_thigh_joint": 0.25,
  ".*_calf_joint": 0.25,
}


def get_go2_robot_cfg() -> EntityCfg:
  """Get a fresh Go2 robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=GO2_ARTICULATION,
  )
