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


PROGRESS_STEP = 0.25  # m closer to the waypoint that counts as progress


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
    # "No progress" timer (Stage 2b round 3): seconds since the dog last got
    # PROGRESS_STEP closer to its current waypoint. Freezing and dancing on the
    # spot both keep it running; reset on every new waypoint and every round.
    self.no_progress_time = torch.zeros(n, device=dev)
    self._ref_dist = torch.full((n,), 1.0e9, device=dev)
    self._prev_idx = torch.zeros(n, dtype=torch.long, device=dev)
    self.hard_started = torch.zeros(n, dtype=torch.bool, device=dev)
    self.hard_mode = torch.zeros(n, dtype=torch.long, device=dev)
    """0 normal/anywhere, 1 descent start, 2 climb start (for checks)."""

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
    self.no_progress_time[env_ids] = 0.0
    self._ref_dist[env_ids] = 1.0e9
    self._prev_idx[env_ids] = 0
    self.hard_started[env_ids] = False
    self.hard_mode[env_ids] = 0
    length = first_leg + rem[:, 0]
    self.route_length[env_ids] = length
    self.time_limit[env_ids] = length / cfg.min_avg_speed + cfg.time_margin_s
    self.metrics["route_length"][env_ids] = length
    if cfg.hard_start_prob > 0:
      self._hard_start(env_ids)

  # --- hard starts (Stage 2b v2) ---------------------------------------------

  def _build_ground(self) -> None:
    """Per-tile heightfields and 3D-piece positions, for picking start spots."""
    import mujoco
    import numpy as np

    ter = self._env.scene.terrain
    m = self._env.sim.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    origins = ter.terrain_origins.cpu().numpy()  # [rows, cols, 3]
    rows, cols = origins.shape[:2]
    flat_o = origins.reshape(-1, 3)[:, :2]
    tiles, half, res = {}, None, None
    pieces: dict[int, list] = {}
    for g in range(m.ngeom):
      if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) != "terrain":
        continue
      xy = d.geom_xpos[g][:2]
      k = int(np.argmin(np.linalg.norm(flat_o - xy, axis=1)))
      if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD:
        hf = m.geom_dataid[g]
        nr, nc = int(m.hfield_nrow[hf]), int(m.hfield_ncol[hf])
        adr = m.hfield_adr[hf]
        h = m.hfield_data[adr:adr + nr * nc].reshape(nr, nc) * m.hfield_size[hf][2] + d.geom_xpos[g][2]
        tiles[k] = h.T  # back to [x, y]
        half = float(m.hfield_size[hf][0])
        res = 2 * half / nc
      elif m.geom_rbound[g] < 3.0:  # skip the terrain border boxes (100 m long): not rubble
        pieces.setdefault(k, []).append((xy[0], xy[1], float(m.geom_rbound[g])))
    n = next(iter(tiles.values())).shape[0]
    grid = np.zeros((rows * cols, n, n), dtype=np.float32)
    for k, h in tiles.items():
      grid[k] = h
    pmax = max([len(v) for v in pieces.values()] + [1])
    pc = np.full((rows * cols, pmax, 3), [1e6, 1e6, 0.0], dtype=np.float32)
    for k, v in pieces.items():
      pc[k, :len(v)] = v
    dev = self.device
    self._ground = torch.tensor(grid, device=dev)
    self._pieces = torch.tensor(pc, device=dev)
    self._tile_half, self._tile_res, self._tile_cols = half, res, cols

  def ground_at(self, xy: torch.Tensor) -> torch.Tensor:
    """Heightfield ground height [num_envs] under world points xy [num_envs, 2],
    on each dog's own tile (3D rubble pieces not included). Run 8 (crest speed limit)."""
    if not hasattr(self, "_ground"):
      self._build_ground()
    ter = self._env.scene.terrain
    tile = ter.terrain_levels * self._tile_cols + ter.terrain_types
    N = self._ground.shape[-1]
    local = xy - (self._env.scene.env_origins[:, :2] - self._tile_half)
    ix = (local[:, 0] / self._tile_res).long().clamp(0, N - 1)
    iy = (local[:, 1] / self._tile_res).long().clamp(0, N - 1)
    return self._ground[tile, ix, iy]

  def _hard_start(self, env_ids: torch.Tensor) -> None:
    """Move some resetting dogs to a gentle, piece-free spot along their route,
    facing roughly towards the next waypoint, so rare situations (right in
    front of a ledge or column) get practised. Falls back to the normal start
    when no good spot is found."""
    cfg, dev = self.cfg, self.device
    pick = env_ids[torch.rand(len(env_ids), device=dev) < cfg.hard_start_prob]
    if len(pick) == 0:
      return
    if not hasattr(self, "_ground"):
      self._build_ground()
    ter = self._env.scene.terrain
    n, tries = len(pick), 16
    tile = ter.terrain_levels[pick] * self._tile_cols + ter.terrain_types[pick]
    centre = self._env.scene.env_origins[pick, :2]
    count = self.num_waypoints[pick]
    leg = (torch.rand(n, tries, device=dev) * count.unsqueeze(1)).long()  # 0..count-1
    wps = self.waypoints_w[pick, :, :2]  # [n, k, 2]
    end = torch.gather(wps, 1, leg.unsqueeze(-1).expand(-1, -1, 2))
    prev = torch.gather(wps, 1, (leg - 1).clamp(min=0).unsqueeze(-1).expand(-1, -1, 2))
    prev = torch.where((leg == 0).unsqueeze(-1), centre.unsqueeze(1), prev)
    u = torch.empty(n, tries, 1, device=dev).uniform_(0.25, 0.85)
    cand = prev + u * (end - prev)  # [n, tries, 2]

    # ground under a 0.4 x 0.4 m footprint (5 x 5 samples)
    g = self._ground[tile]  # [n, N, N]
    N = g.shape[-1]
    off = torch.linspace(-0.2, 0.2, 5, device=dev)
    ox, oy = torch.meshgrid(off, off, indexing="ij")
    local = cand - (centre.unsqueeze(1) - self._tile_half)  # tile-local
    ix = ((local[..., 0:1] + ox.flatten()) / self._tile_res).long().clamp(0, N - 1)
    iy = ((local[..., 1:2] + oy.flatten()) / self._tile_res).long().clamp(0, N - 1)
    rows = torch.arange(n, device=dev).view(n, 1, 1)
    hs = g[rows, ix, iy]  # [n, tries, 25]
    flat_ok = (hs.max(-1).values - hs.min(-1).values) < cfg.hard_start_flat
    pcs = self._pieces[tile]  # [n, P, 3]
    gap = torch.norm(cand.unsqueeze(2) - pcs[:, None, :, :2], dim=-1) - pcs[:, None, :, 2]
    clear_ok = (gap > cfg.hard_start_clear).all(-1)
    ok = flat_ok & clear_ok

    # Modes (Run 7): 0 = anywhere ok, 1 = mound top with the route going down
    # ahead (descent practice), 2 = mound foot with the route going up ahead
    # (keep the climbing skill). A dog whose mode finds no spot falls back to
    # mode 0. Height change over the next 1 m along the leg direction:
    leg_dir = end - prev
    leg_dir = leg_dir / torch.norm(leg_dir, dim=-1, keepdim=True).clamp(min=1e-6)
    ahead = local + cfg.hard_start_look * leg_dir
    ax = (ahead[..., 0] / self._tile_res).long().clamp(0, N - 1)
    ay = (ahead[..., 1] / self._tile_res).long().clamp(0, N - 1)
    rows2 = torch.arange(n, device=dev).view(n, 1)
    drop = g[rows2, ax, ay] - hs.mean(-1)  # [n, tries], <0 = going down
    mode = torch.zeros(n, dtype=torch.long, device=dev)
    r_mode = torch.rand(n, device=dev)
    mode[r_mode < cfg.hard_start_downhill + cfg.hard_start_uphill] = 2
    mode[r_mode < cfg.hard_start_downhill] = 1
    want = torch.where((mode == 1).unsqueeze(1), drop < -cfg.hard_start_slope_drop,
                       torch.where((mode == 2).unsqueeze(1), drop > cfg.hard_start_slope_drop,
                                   torch.ones_like(ok)))
    # Slope starts may stand on a mild slope themselves (looser footprint).
    slope_ok = ((hs.max(-1).values - hs.min(-1).values) < cfg.hard_start_slope_flat) & clear_ok
    good = slope_ok & want & (mode > 0).unsqueeze(1)
    aimed = good.any(1)
    ok = torch.where(aimed.unsqueeze(1), good, ok)
    has = ok.any(1)
    if not has.any():
      return
    first = torch.argmax(ok.int(), dim=1)
    r = torch.arange(n, device=dev)
    sel = has.nonzero().flatten()
    ids = pick[sel]
    p = cand[r, first][sel]
    j = leg[r, first][sel]
    ground = hs[r, first].max(-1).values[sel]
    target = wps[sel, :][torch.arange(len(sel), device=dev), j]

    self.idx[ids] = j
    self.start_w[ids, :2] = p
    self.start_w[ids, 2] = ground
    length = torch.norm(target - p, dim=-1) + self.remaining[ids, j]
    self.route_length[ids] = length
    self.time_limit[ids] = length / cfg.min_avg_speed + cfg.time_margin_s
    self.metrics["route_length"][ids] = length

    head = torch.atan2(target[:, 1] - p[:, 1], target[:, 0] - p[:, 0])
    # Slope starts face (nearly) along the slope; others anywhere within +-90 deg.
    spread = torch.where(aimed[sel], math.radians(20.0), math.pi / 2)
    yaw = head + (2 * torch.rand(len(ids), device=dev) - 1) * spread
    self.hard_mode[ids] = torch.where(aimed[sel], mode[sel], torch.zeros_like(mode[sel]))
    pose = torch.zeros(len(ids), 7, device=dev)
    pose[:, :2] = p
    pose[:, 2] = ground + self.robot.data.default_root_state[ids, 2] + 0.03
    pose[:, 3] = torch.cos(yaw / 2)
    pose[:, 6] = torch.sin(yaw / 2)
    self.robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    self.hard_started[ids] = True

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
    dist = self.distance_xy()
    new_wp = self.idx != self._prev_idx
    better = dist < self._ref_dist - PROGRESS_STEP
    reset = new_wp | better | self.finished
    self._ref_dist = torch.where(new_wp | better, dist, self._ref_dist)
    self.no_progress_time = torch.where(reset, torch.zeros_like(self.no_progress_time),
                                        self.no_progress_time + self._env.step_dt)
    self._prev_idx = self.idx.clone()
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
  hard_start_prob: float = 0.0
  """Share of rounds that start somewhere along the route instead of at A."""
  hard_start_flat: float = 0.06
  """A hard-start spot's 0.4 x 0.4 m footprint varies by less than this (m)."""
  hard_start_clear: float = 0.5
  """...and is at least this far (m) from any 3D rubble piece."""
  hard_start_downhill: float = 0.0
  """Share of hard starts placed where the route drops ahead (mound tops)."""
  hard_start_uphill: float = 0.0
  """Share of hard starts placed where the route rises ahead (mound feet)."""
  hard_start_slope_drop: float = 0.15
  """Height change (m) over the next `hard_start_look` m that counts as a slope."""
  hard_start_look: float = 1.2
  hard_start_slope_flat: float = 0.12
  """Footprint height range allowed for slope starts (~15 deg over 0.4 m)."""

  def build(self, env: ManagerBasedRlEnv) -> RouteCommand:
    return RouteCommand(self, env)
