"""Runner for terrain-conditioned locomotion."""

import shutil
from pathlib import Path
from typing import Any, cast

from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.terrain_conditioned.rl.algorithm import TerrainPPO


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
