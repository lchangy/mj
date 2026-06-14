from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.terrain_conditioned.rl import TerrainConditionedOnPolicyRunner

from .env_cfgs import unitree_go2_terrain_conditioned_env_cfg
from .rl_cfg import unitree_go2_terrain_conditioned_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Go2-Terrain-Conditioned",
  env_cfg=unitree_go2_terrain_conditioned_env_cfg(),
  play_env_cfg=unitree_go2_terrain_conditioned_env_cfg(play=True),
  rl_cfg=unitree_go2_terrain_conditioned_ppo_runner_cfg(),
  runner_cls=TerrainConditionedOnPolicyRunner,
)
