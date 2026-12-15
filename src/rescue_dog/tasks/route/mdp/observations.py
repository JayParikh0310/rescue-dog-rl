"""Observations for route following (layout fixed from Stage 2a onwards)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import RayCastSensor

  from .route_command import RouteCommand


def _term(env: ManagerBasedRlEnv, name: str) -> RouteCommand:
  return env.command_manager.get_term(name)  # type: ignore[return-value]


def _clip(vec: torch.Tensor, max_distance: float) -> torch.Tensor:
  norm = torch.norm(vec, dim=-1, keepdim=True).clamp(min=1e-6)
  return vec * torch.clamp(max_distance / norm, max=1.0)


def waypoints_b(
  env: ManagerBasedRlEnv, command_name: str = "route", max_distance: float = 10.0
) -> torch.Tensor:
  """[current waypoint (x, y), next waypoint (x, y), is-final flag] in the
  dog's yaw frame, metres. On the final leg 'next' equals 'current'."""
  t = _term(env, command_name)
  cur = _clip(t.vector_b(t.current_w())[:, :2], max_distance)
  nxt = _clip(t.vector_b(t.next_w())[:, :2], max_distance)
  return torch.cat([cur, nxt, t.is_final().float().unsqueeze(-1)], dim=-1)


def route_time_left(env: ManagerBasedRlEnv, command_name: str = "route") -> torch.Tensor:
  """Fraction of this route's time limit still remaining (1 -> 0)."""
  t = _term(env, command_name)
  elapsed = env.episode_length_buf.float() * env.step_dt
  return (1.0 - elapsed / t.time_limit).clamp(0.0, 1.0).unsqueeze(-1)


def ray_distances(
  env: ManagerBasedRlEnv, sensor_name: str, max_distance: float | None = None
) -> torch.Tensor:
  """Distance along each ray (e.g. up to a ceiling); misses read as max_distance."""
  sensor: RayCastSensor = env.scene[sensor_name]
  cap = max_distance if max_distance is not None else sensor.cfg.max_distance
  d = sensor.data.distances
  return torch.where(d < 0, torch.full_like(d, cap), d.clamp(max=cap))


def stuck_time(env: ManagerBasedRlEnv, command_name: str = "route", scale_s: float = 8.0) -> torch.Tensor:
  """Seconds since the dog last got 0.25 m closer to its waypoint, divided by
  `scale_s` and capped at 1 (8 s = the stuck limit). Added in Run 8: without
  it (and without memory) a dog that has stopped sees the same picture every
  step and keeps choosing "stand", so it cannot tell it should try something
  else."""
  t = _term(env, command_name)
  return (t.no_progress_time / scale_s).clamp(0.0, 1.0).unsqueeze(-1)
