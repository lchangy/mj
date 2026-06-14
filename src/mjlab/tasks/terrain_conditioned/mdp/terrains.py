"""Terrain presets for the Go2 terrain-conditioned task."""

from dataclasses import replace

from mjlab.terrains.config import (
  flat,
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  perlin_noise,
  pyramid_stairs,
  pyramid_stairs_inv,
)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

TERRAIN_BETA_NAMES = (
  "stairs_up",
  "stairs_down",
  "flat",
  "slope_up",
  "slope_down",
  "rough",
)

TERRAIN_BETA_IDS = (0, 0, 1, 2, 2, 3)

TERRAIN_CONDITIONED_TERRAINS_CFG = TerrainGeneratorCfg(
  seed=42,
  curriculum=True,
  size=(25.0, 25.0),
  border_width=20.0,
  num_rows=6,
  num_cols=6,
  sub_terrains={
    "stairs_up": pyramid_stairs(
      proportion=0.125,
      step_height_range=(0.10, 0.34),
      step_width=0.6,
      platform_width=3.0,
      border_width=0.2,
    ),
    "stairs_down": pyramid_stairs_inv(
      proportion=0.125,
      step_height_range=(0.10, 0.34),
      step_width=0.6,
      platform_width=3.0,
      border_width=0.2,
    ),
    "flat": flat(proportion=0.25),
    "slope_up": hf_pyramid_slope(
      proportion=0.125,
      slope_range=(0.05, 0.55),
      platform_width=1.8,
      border_width=0.2,
    ),
    "slope_down": hf_pyramid_slope_inv(
      proportion=0.125,
      slope_range=(0.05, 0.55),
      platform_width=1.8,
      border_width=0.2,
    ),
    "rough": perlin_noise(
      proportion=0.25,
      height_range=(0.06, 0.40),
      octaves=5,
      persistence=0.5,
      lacunarity=2.0,
      scale=2.5,
      horizontal_scale=0.1,
      resolution=0.05,
      border_width=0.2,
    ),
  },
  add_lights=True,
)


def make_terrain_conditioned_terrain_cfg() -> TerrainGeneratorCfg:
  """Return a fresh terrain generator config for this task."""
  return replace(TERRAIN_CONDITIONED_TERRAINS_CFG)
