"""Waypoint routes (Stage 2 onwards): the drone's plan, as the dog sees it.

Each episode gets a winding route of 2-5 waypoints inside its 16 x 16 m tile.
The dog spawns at the tile centre (A = waypoint 0's start). A small,
non-learned "waypoint manager" (this class) hands the dog the next waypoint as
soon as it is within `switch_radius` of the current one. Only the final
waypoint (the survivor) is a place to stop and stay.

The policy sees the current waypoint, the one after it, and whether the
current one is the final one (observations.py). Rewards use the remaining
route length, so switching waypoints doesn't make the reward jump
(rewards.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class RouteCommand(CommandTerm):
  cfg: RouteCommandCfg

  def __init__(self, cfg: RouteCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    n, dev, k = self.num_envs, self.device, cfg.max_waypoints

    self.start_w = torch.zeros(n, 3, device=dev)  # A (nominal spawn point)
    self.waypoints_w = torch.zeros(n, k, 3, device=dev)  # padded with the final one
    self.num_waypoints = torch.ones(n, dtype=torch.long, device=dev)
    self.idx = torch.zeros(n, dtype=torch.long, device=dev)  # current waypoint
    # remaining[i, j] = route length from waypoint j to the final waypoint.
    self.remaining = torch.zeros(n, k, device=dev)
    self.route_length = torch.zeros(n, device=dev)
    self.time_limit = torch.full((n,), 1.0e9, device=dev)  # seconds, per env
    self.intent_b = torch.zeros(n, 3, device=dev)
    self.finished = torch.zeros(n, dtype=torch.bool, device=dev)
    self.time_at_goal = torch.zeros(n, device=dev)  # seconds since the final waypoint was reached

    self.metrics["success"] = torch.zeros(n, device=dev)
    self.metrics["waypoints_reached_frac"] = torch.zeros(n, device=dev)
    self.metrics["time_to_goal"] = torch.zeros(n, device=dev)
    self.metrics["route_length"] = torch.zeros(n, device=dev)
    self.metrics["route_left"] = torch.zeros(n, device=dev)

  # --- helpers used by observations, rewards and terminations -------------

  @property
  def command(self) -> torch.Tensor:
    """Motion intent for the reused style rewards (unit vector or zero)."""
    return self.intent_b

  def _gather(self, j: torch.Tensor) -> torch.Tensor:
    return self.waypoints_w[torch.arange(self.num_envs, device=self.device), j]

  def current_w(self) -> torch.Tensor:
    return self._gather(self.idx)

  def next_w(self) -> torch.Tensor:
    return self._gather(torch.minimum(self.idx + 1, self.num_waypoints - 1))

  def previous_w(self) -> torch.Tensor:
    prev = self._gather((self.idx - 1).clamp(min=0))
    return torch.where((self.idx == 0).unsqueeze(-1), self.start_w, prev)

  def is_final(self) -> torch.Tensor:
    return self.idx >= self.num_waypoints - 1

  def vector_b(self, target_w: torch.Tensor) -> torch.Tensor:
    """Target position relative to the dog, in its yaw frame (x fwd, y left)."""
    delta = target_w - self.robot.data.root_link_pos_w
    delta[:, 2] = 0.0
    return quat_apply_inverse(yaw_quat(self.robot.data.root_link_quat_w), delta)

  def distance_xy(self) -> torch.Tensor:
    """Distance to the current waypoint."""
    return torch.norm(self.current_w()[:, :2] - self.robot.data.root_link_pos_w[:, :2], dim=-1)

  def route_left(self) -> torch.Tensor:
    """Distance still to go: to the current waypoint, then along the route."""
    rem = self.remaining[torch.arange(self.num_envs, device=self.device), self.idx]
    return self.distance_xy() + rem

  def at_final(self) -> torch.Tensor:
    return self.is_final() & (self.distance_xy() < self.cfg.switch_radius)

  # --- sampling --------------------------------------------------------------

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Geometry only: robot positions are stale during reset, never read them.
    cfg, dev = self.cfg, self.device
    n, k = len(env_ids), cfg.max_waypoints
    origins = self._env.scene.env_origins[env_ids]
    half = cfg.area_half_size

    count = torch.randint(cfg.num_waypoints_range[0], cfg.num_waypoints_range[1] + 1,
                          (n,), device=dev)
    pts = torch.zeros(n, k, 2, device=dev)
    pos = torch.zeros(n, 2, device=dev)  # relative to the tile centre (A)
    heading = torch.rand(n, device=dev) * 2 * math.pi
    tries = 12
    for j in range(k):
      seg = torch.empty(n, tries, device=dev).uniform_(*cfg.segment_length_range)
      turn = torch.empty(n, tries, device=dev).uniform_(-cfg.max_turn, cfg.max_turn)
      if j == 0:
        turn = turn * 0 + torch.rand(n, tries, device=dev) * 2 * math.pi
      cand_h = heading.unsqueeze(1) + turn
      cand = pos.unsqueeze(1) + seg.unsqueeze(-1) * torch.stack(
        [torch.cos(cand_h), torch.sin(cand_h)], dim=-1)
      inside = (cand.abs() <= half).all(dim=-1)  # [n, tries]
      first = torch.argmax(inside.int(), dim=1)
      ok = inside.any(dim=1)
      rows = torch.arange(n, device=dev)
      chosen = cand[rows, first]
      chosen_h = cand_h[rows, first]
      # No valid candidate: head back towards the centre instead.
      back = pos * (1 - cfg.segment_length_range[0] / pos.norm(dim=-1, keepdim=True).clamp(min=1e-6))
      chosen = torch.where(ok.unsqueeze(-1), chosen, back)
      chosen_h = torch.where(ok, chosen_h, torch.atan2(-pos[:, 1], -pos[:, 0]))
      pts[:, j] = chosen
      pos, heading = chosen, chosen_h

    # Pad unused slots with the final waypoint.
    slot = torch.arange(k, device=dev).unsqueeze(0)
    last = pts[torch.arange(n, device=dev), count - 1]
    pts = torch.where((slot < count.unsqueeze(1)).unsqueeze(-1), pts, last.unsqueeze(1))

    seg_len = torch.norm(torch.diff(pts, dim=1), dim=-1)  # [n, k-1]
    rem = torch.zeros(n, k, device=dev)
    rem[:, :-1] = torch.flip(torch.cumsum(torch.flip(seg_len, [1]), 1), [1])
    first_leg = pts[:, 0].norm(dim=-1)

    self.start_w[env_ids] = origins
    self.waypoints_w[env_ids, :, :2] = pts + origins[:, None, :2]
    self.waypoints_w[env_ids, :, 2] = origins[:, None, 2]
    self.num_waypoints[env_ids] = count
    self.remaining[env_ids] = rem
    self.idx[env_ids] = 0
    self.finished[env_ids] = False
    self.time_at_goal[env_ids] = 0.0
    length = first_leg + rem[:, 0]
    self.route_length[env_ids] = length
    self.time_limit[env_ids] = length / cfg.min_avg_speed + cfg.time_margin_s
    self.metrics["route_length"][env_ids] = length

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is None:
      # Waypoint manager: advance when close to an intermediate waypoint.
      advance = (~self.is_final()) & (self.distance_xy() < self.cfg.switch_radius)
      self.idx = torch.where(advance, self.idx + 1, self.idx)
    vec_b = self.vector_b(self.current_w())
    dist = torch.norm(vec_b[:, :2], dim=-1, keepdim=True)
    moving = ~(self.is_final().unsqueeze(-1) & (dist < self.cfg.switch_radius))
    self.intent_b = torch.where(moving, vec_b / dist.clamp(min=1e-6), torch.zeros_like(vec_b))

  def _update_metrics(self) -> None:
    self.time_at_goal += self.finished.float() * self._env.step_dt
    self.finished |= self.at_final()
    self.metrics["success"] = self.finished.float()
    passed = self.idx.float() + self.finished.float()
    self.metrics["waypoints_reached_frac"] = passed / self.num_waypoints.float()
    self.metrics["time_to_goal"] += (~self.finished).float() * self._env.step_dt
    self.metrics["route_left"] = self.route_left()

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    wps = self.waypoints_w.cpu().numpy()
    counts = self.num_waypoints.cpu().numpy()
    idx = self.idx.cpu().numpy()
    for i in visualizer.get_env_indices(self.num_envs):
      for j in range(counts[i]):
        p = wps[i, j]
        final = j == counts[i] - 1
        h = 1.0 if final else 0.3
        col = (1.0, 0.3, 0.0, 0.9) if final else (
          (0.2, 0.8, 1.0, 0.9) if j >= idx[i] else (0.5, 0.5, 0.5, 0.4))
        visualizer.add_cylinder(p, p + [0.0, 0.0, h], 0.04 if final else 0.03, col)


@dataclass(kw_only=True)
class RouteCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # once per episode
  max_waypoints: int = 5
  num_waypoints_range: tuple[int, int] = (2, 5)
  segment_length_range: tuple[float, float] = (3.0, 6.0)
  max_turn: float = math.radians(100.0)
  """Largest change of direction between two route segments."""
  area_half_size: float = 6.5
  """Waypoints stay within this distance (x and y) of the tile centre."""
  switch_radius: float = 0.5
  """Within this distance a waypoint counts as reached."""
  min_avg_speed: float = 0.6
  """Per-route time limit = route length / this speed + time_margin_s."""
  time_margin_s: float = 8.0

  def build(self, env: ManagerBasedRlEnv) -> RouteCommand:
    return RouteCommand(self, env)
