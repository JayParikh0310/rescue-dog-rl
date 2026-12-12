"""Route-following terminations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from .route_command import RouteCommand


def _term(env: ManagerBasedRlEnv, name: str) -> RouteCommand:
  return env.command_manager.get_term(name)  # type: ignore[return-value]


def off_route(env: ManagerBasedRlEnv, command_name: str = "route",
              max_distance: float = 2.0) -> torch.Tensor:
  """True when the dog is more than max_distance from its current leg
  (the segment from the previous waypoint to the current one)."""
  t = _term(env, command_name)
  a, b = t.previous_w()[:, :2], t.current_w()[:, :2]
  p = t.robot.data.root_link_pos_w[:, :2]
  ab = b - a
  s = torch.sum((p - a) * ab, dim=-1) / torch.sum(ab * ab, dim=-1).clamp(min=1e-6)
  closest = a + s.clamp(0.0, 1.0).unsqueeze(-1) * ab
  off = torch.norm(p - closest, dim=-1) > max_distance
  return off & (env.episode_length_buf > 2)


def route_time_out(env: ManagerBasedRlEnv, command_name: str = "route") -> torch.Tensor:
  """The route's own time limit (length / min speed + margin) has run out."""
  t = _term(env, command_name)
  return env.episode_length_buf.float() * env.step_dt >= t.time_limit


def rested_at_goal(env: ManagerBasedRlEnv, command_name: str = "route",
                   hold_s: float = 3.0) -> torch.Tensor:
  """End the round `hold_s` seconds after the final waypoint was reached
  (counted as a time-out, not a failure). Still teaches stopping at the
  survivor, without whole minutes of standing (Stage 2b decision)."""
  return _term(env, command_name).time_at_goal >= hold_s


def stuck(env: ManagerBasedRlEnv, command_name: str = "route", limit_s: float = 8.0) -> torch.Tensor:
  """No progress toward the waypoint for `limit_s` seconds: end the round as a
  failure (it gets the termination penalty and doesn't waste sim time)."""
  t = _term(env, command_name)
  return (t.no_progress_time > limit_s) & ~t.finished
