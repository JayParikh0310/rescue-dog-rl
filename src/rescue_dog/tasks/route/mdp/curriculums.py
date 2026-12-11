"""Rubble-level curriculum for routes (Stage 2b onwards)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from .route_command import RouteCommand


def route_terrain_levels(env: ManagerBasedRlEnv, env_ids: torch.Tensor,
                         command_name: str = "route",
                         demote_below: float = 0.5) -> dict[str, torch.Tensor]:
  """Promote a dog that finished its whole route; demote one that covered less
  than `demote_below` of it (fell early, got lost, froze). Runs at reset, while
  the command still holds the finished episode's route.

  A dog promoted past the top level goes to a random level (mjlab's rule), so
  dogs that have mastered everything keep practising all levels.
  """
  terrain = env.scene.terrain
  assert terrain is not None
  t: RouteCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  done_frac = 1.0 - t.route_left()[env_ids] / t.route_length[env_ids].clamp(min=1e-6)
  move_up = t.finished[env_ids].clone()
  move_down = (done_frac < demote_below) & ~move_up
  if env.common_step_counter == 0:  # first reset: nothing has been walked yet
    move_up[:] = False
    move_down[:] = False
  terrain.update_env_origins(env_ids, move_up, move_down)
  levels = terrain.terrain_levels.float()
  out: dict[str, torch.Tensor] = {"mean": levels.mean(), "max": levels.max()}
  n_levels = int(terrain.terrain_origins.shape[0]) if terrain.terrain_origins is not None else 1
  for lv in range(n_levels):
    out[f"share_level_{lv}"] = (terrain.terrain_levels == lv).float().mean()
  return out
