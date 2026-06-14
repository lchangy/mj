# Go2 Terrain-Conditioned Migration Progress

This document records the current mjlab implementation state for the native
Go2 terrain-conditioned locomotion task.

## Goal

Port the UniLab-style Go2 terrain-conditioned experiment into mjlab without
depending on UniLab runtime contracts. The task should use mjlab-native scene
composition, terrain generation, observation managers, reward/event/curriculum
terms, RSL-RL runner lifecycle, and export/play support.

Primary CLI targets:

```sh
uv run train Mjlab-Go2-Terrain-Conditioned --gpu-ids [0]
uv run play Mjlab-Go2-Terrain-Conditioned --agent trained --checkpoint-file <path>
```

## Current Implementation

The task is registered as:

```text
Mjlab-Go2-Terrain-Conditioned
```

Implemented package layout:

```text
src/mjlab/tasks/terrain_conditioned/
  __init__.py
  config/go2/env_cfgs.py
  config/go2/rl_cfg.py
  mdp/commands.py
  mdp/curriculums.py
  mdp/events.py
  mdp/observations.py
  mdp/terrains.py
  rl/algorithm.py
  rl/models.py
  rl/runner.py
```

Go2 asset support is added under:

```text
src/mjlab/asset_zoo/robots/unitree_go2/
```

`src/mjlab/asset_zoo/robots/__init__.py` exports:

- `GO2_ACTION_SCALE`
- `get_go2_robot_cfg`

## Terrain

The terrain generator uses six curriculum columns:

- `stairs_up`
- `stairs_down`
- `flat`
- `slope_up`
- `slope_down`
- `rough`

The beta mapping compresses these six terrain columns to four policy beta IDs:

```text
stairs_up/down -> stairs beta
flat           -> flat beta
slope_up/down  -> slope beta
rough          -> rough beta
```

Current rough terrain uses Perlin heightfield noise:

```text
height_range=(0.06, 0.40)
octaves=5
persistence=0.5
lacunarity=2.0
scale=2.5
horizontal_scale=0.1
resolution=0.05
border_width=0.2
```

The stairs center platform width is reduced to `3.0` for both upward and
downward stairs.

## Observations

Actor observation group:

```text
actor.policy: 8 x 49 = 392
```

The one-step policy frame contains base angular velocity, projected gravity,
velocity command, terrain beta, joint position delta, joint velocity, and
previous action.

Critic observation group:

```text
critic: 270
```

The critic includes privileged base state, terrain height scan, latent targets,
and base velocity target terms.

Terrain beta comes from terrain placement metadata, not runtime XML or hot-path
asset inspection.

## Policy And Learning

The actor is implemented in `TerrainActorModel` with:

- shared LSTM temporal encoder with separated heads
- beta embedding and beta dropout
- separated `u_dyn` and `u_ssl` context routing
- observation dynamics encoder
- beta classifier head for estimated beta selection
- FiLM-conditioned residual MoE policy experts
- gate regularization, gate balance, beta consistency, and context decorrelation

The critic is implemented in `TerrainCriticModel` and uses the full privileged
critic input.

`TerrainPPO` subclasses the RSL-RL PPO path and adds the terrain auxiliary loss
terms while preserving the standard rollout, return, storage, checkpoint, and
runner lifecycle.

The learning design supports staged privileged context usage:

- Stage 1: privileged/context truth is available for training.
- Stage 2: annulling gradually replaces privileged context with estimated
  context for deployment-like inference.

The current policy config uses `learning_stage="auto"` and schedules privileged
context ratio from `1.0` to `0.0`.

## Curriculum And Randomization

Training includes:

- terrain level curriculum by terrain type
- terrain-aware command curriculum
- harder flat-ground velocity curriculum
- flat-only wrench disturbance curriculum
- startup physics domain randomization for inertia, COM, joint damping,
  armature, friction, motor gains, encoder bias, and foot friction

Play mode disables training curriculum and observation corruption, removes the
flat wrench disturbance, and randomizes terrain assignment on reset for
evaluation coverage.

## Validation

Current targeted checks:

```sh
make check
UV_CACHE_DIR=/home/orion/Desktop/mjlab/.uv-cache \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run pytest tests/test_terrain_conditioned_task.py \
    tests/test_perlin_terrain.py \
    tests/test_asset_zoo.py -q
```

Latest result:

```text
make check: passed
14 targeted tests: passed
```
