"""Goal observations for the A->B task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from .goal_command import GoalCommand


def goal_position_b(
  env: ManagerBasedRlEnv, command_name: str = "goal", max_distance: float = 10.0
) -> torch.Tensor:
  """Where B is, relative to the dog: (forward, left) in metres, in its yaw frame.

  Longer vectors are shortened to `max_distance` so the input stays bounded.
  """
  term: GoalCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  vec = term.goal_vector_b()[:, :2]
  norm = torch.norm(vec, dim=-1, keepdim=True).clamp(min=1e-6)
  return vec * torch.clamp(max_distance / norm, max=1.0)


def time_left(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Fraction of the episode still remaining (1 at the start, 0 at the timeout)."""
  frac = 1.0 - env.episode_length_buf.float() / env.max_episode_length
  return frac.unsqueeze(-1)
