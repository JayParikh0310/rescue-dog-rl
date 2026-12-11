"""Terminations for the A->B task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from .goal_command import GoalCommand


def left_corridor(
  env: ManagerBasedRlEnv, command_name: str = "goal", max_distance: float = 2.0
) -> torch.Tensor:
  """True when the dog is more than `max_distance` from the A->B line segment.

  This covers wandering sideways, going backwards past A and overshooting B.
  """
  term: GoalCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  a = term.start_pos_w[:, :2]
  b = term.goal_pos_w[:, :2]
  p = term.robot.data.root_link_pos_w[:, :2]
  ab = b - a
  t = (torch.sum((p - a) * ab, dim=-1) / torch.sum(ab * ab, dim=-1).clamp(min=1e-6))
  closest = a + t.clamp(0.0, 1.0).unsqueeze(-1) * ab
  off = torch.norm(p - closest, dim=-1) > max_distance
  # Ignore the first steps after a reset, while positions may still be stale.
  return off & (env.episode_length_buf > 2)
