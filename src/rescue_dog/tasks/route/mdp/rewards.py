"""Route-following rewards.

As in Stage 1, mjlab multiplies rewards by dt (0.02 s): weights are "per
second", and one-off events return 1/dt so the weight is the one-off amount.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from .route_command import RouteCommand

_ROBOT = SceneEntityCfg("robot")


def _term(env: ManagerBasedRlEnv, name: str) -> RouteCommand:
  return env.command_manager.get_term(name)  # type: ignore[return-value]


class route_progress:
  """Metres of route completed per second, clipped to +-max_speed.

  Uses "route left" = distance to the current waypoint + the rest of the
  route after it. That changes smoothly when a waypoint is passed, and over an
  episode it sums to the route actually covered (potential-based shaping, so
  it can't be farmed). 0 on the first step after a reset.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.prev = torch.zeros(env.num_envs, device=env.device)
    self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, command_name: str = "route",
               max_speed: float = 2.0) -> torch.Tensor:
    left = _term(env, command_name).route_left()
    rate = (self.prev - left) / env.step_dt
    out = torch.where(self.fresh, torch.zeros_like(left), rate.clamp(-max_speed, max_speed))
    self.prev = left
    self.fresh[:] = False
    return out

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.fresh[slice(None) if env_ids is None else env_ids] = True


class waypoint_bonus:
  """One-off bonus per waypoint reached. `final=True`: only the final one
  (the survivor); `final=False`: only the intermediate ones."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.paid_upto = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, final: bool, command_name: str = "route") -> torch.Tensor:
    t = _term(env, command_name)
    arrived = t.distance_xy() < t.cfg.switch_radius
    new = arrived & (t.idx > self.paid_upto)
    self.paid_upto = torch.where(new, t.idx, self.paid_upto)
    kind = t.is_final() if final else ~t.is_final()
    return (new & kind).float() / env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.paid_upto[slice(None) if env_ids is None else env_ids] = -1


def stand_at_final(env: ManagerBasedRlEnv, command_name: str = "route",
                   std: float = 0.5, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Per second spent calmly at the final waypoint (the survivor)."""
  asset: Entity = env.scene[asset_cfg.name]
  v = asset.data.root_link_lin_vel_b[:, :2]
  wz = asset.data.root_link_ang_vel_b[:, 2]
  motion = torch.sum(v**2, dim=-1) + 0.25 * wz**2
  return _term(env, command_name).at_final().float() * torch.exp(-motion / std**2)


def route_time_penalty(env: ManagerBasedRlEnv, command_name: str = "route") -> torch.Tensor:
  """1 per second until the final waypoint is reached (use a negative weight)."""
  return (~_term(env, command_name).at_final()).float()


def heading_to_waypoint(env: ManagerBasedRlEnv, command_name: str = "route",
                        min_distance: float = 1.0) -> torch.Tensor:
  """cos(angle to the current waypoint), while further than min_distance."""
  t = _term(env, command_name)
  vec = t.vector_b(t.current_w())[:, :2]
  dist = torch.norm(vec, dim=-1)
  return vec[:, 0] / dist.clamp(min=1e-6) * (dist > min_distance).float()


def stall(env: ManagerBasedRlEnv, command_name: str = "route", min_speed: float = 0.15,
          asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """1 while the dog stands (nearly) still before it has reached the final
  waypoint (use a negative weight). Added after the Stage 2a diagnosis: with
  the waypoint straight behind it, the deterministic brain froze instead of
  picking a side to turn. Turning on the spot counts as moving."""
  t = _term(env, command_name)
  asset: Entity = env.scene[asset_cfg.name]
  speed = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=-1)
  turning = asset.data.root_link_ang_vel_b[:, 2].abs() > 0.5
  return ((speed < min_speed) & ~turning & ~t.finished & (env.episode_length_buf > 25)).float()


def no_progress(env: ManagerBasedRlEnv, command_name: str = "route", grace_s: float = 2.0) -> torch.Tensor:
  """1 while the dog has gone more than `grace_s` without getting 0.25 m
  closer to its waypoint (use a negative weight). Replaces `stall` from round
  3 of Stage 2b: the replay showed dogs freezing with stall active, and
  "dancing" (body swinging left/right) that stall counted as turning."""
  t = _term(env, command_name)
  return ((t.no_progress_time > grace_s) & ~t.finished).float()


def feet_stumble(env: ManagerBasedRlEnv, sensor_name: str = "feet_ground_contact",
                 ratio: float = 2.0, min_force: float = 10.0) -> torch.Tensor:
  """Number of feet hitting the *side* of something: horizontal contact force
  much bigger than vertical (the usual legged-robot "stumble" term). Added
  after the diagnostic video showed trips on columns and a leg hooked behind
  a pillar."""
  f = env.scene[sensor_name].data.force  # [B, feet, 3], world frame (netforce)
  fxy = torch.norm(f[..., :2], dim=-1)
  return ((fxy > min_force) & (fxy > ratio * f[..., 2].abs())).float().sum(dim=-1)


def overspeed(env: ManagerBasedRlEnv, limit: float = 0.8,
              asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """(speed above `limit`)^2, in (m/s)^2 (use a negative weight). Added for the
  skill-curriculum continue run: capping the progress reward alone did not slow
  the round-3 brain (median route speed stayed 1.4-1.7 m/s with a 1.0 cap),
  because arrival bonuses plus discounting still pay for arriving sooner."""
  asset: Entity = env.scene[asset_cfg.name]
  speed = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=-1)
  return (speed - limit).clamp(min=0.0) ** 2


def crash_penalty(env: ManagerBasedRlEnv,
                  term_names: tuple[str, ...] = ("fell_over", "trunk_contact")) -> torch.Tensor:
  """1/dt on the step a round ends by falling over or the body hitting rubble
  (use a negative weight; it adds to the general termination penalty). Added
  for Run 7: before, being stuck (8 s of no-progress penalty + termination)
  cost about twice as much as a fall, which pushes the dog to risk a fall
  instead of pausing to find its footing on a descent."""
  tm = env.termination_manager
  out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for name in term_names:
    if name in tm.active_terms:
      out |= tm.get_term(name)
  return out.float() / env.step_dt


def overspeed_crest(env: ManagerBasedRlEnv, limit: float = 1.2, crest_limit: float = 0.8,
                    drop_deg: float = 12.0, command_name: str = "route",
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Like `overspeed`, but the limit drops to `crest_limit` where the ground
  falls away: on a descent steeper than `drop_deg` (0.3 m behind -> 0.3 m
  ahead) or at a crest (0.3 m -> 1.0 m ahead). Added in Run 8 to test "the dog
  gains too much speed going downhill" directly (Jay's video reading)."""
  asset = env.scene[asset_cfg.name]
  t = env.command_manager.get_term(command_name)
  pos = asset.data.root_link_pos_w[:, :2]
  q = asset.data.root_link_quat_w  # wxyz
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
  g = t.ground_at  # type: ignore[attr-defined]
  tan = math.tan(math.radians(drop_deg))
  down_here = (g(pos + 0.3 * fwd) - g(pos - 0.3 * fwd)) < -0.6 * tan
  crest = (g(pos + 1.0 * fwd) - g(pos + 0.3 * fwd)) < -0.7 * tan
  lim = torch.where(down_here | crest, crest_limit, limit)
  speed = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=-1)
  return (speed - lim).clamp(min=0.0) ** 2


# --- Run 9: "keep your head up" (after the body-hit probe, 2026-12-15) ------
# The probe showed ~80% of body hits are the head sphere (24 cm ahead of the
# trunk centre) touching an edge or piece from below while the dog is pitched
# ~20 deg nose-down and crouched. These three terms warn *before* the touch.

_HEAD_OFFSET = (0.24, 0.0, 0.0)  # head_collision centre in the trunk frame (Go1)
_HEAD_RADIUS = 0.06


def _yaw_forward(q: torch.Tensor) -> torch.Tensor:
  yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
  return torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)


def head_clearance_raw(env: ManagerBasedRlEnv, sensor_name: str = "terrain_scan",
                       ahead: float = 0.08, reach: float = 0.12,
                       asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Gap (m) between the bottom of the head sphere and the highest thing
  (ground or rubble piece) the height-scan rays hit within `reach` of a point
  `ahead` m in front of the head. +1 when no ray is near (nothing below)."""
  from mjlab.utils.lab_api.math import quat_apply

  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.root_link_quat_w
  off = torch.tensor(_HEAD_OFFSET, device=env.device).expand(q.shape[0], 3)
  head = asset.data.root_link_pos_w + quat_apply(q, off)
  centre = head[:, :2] + ahead * _yaw_forward(q)
  data = env.scene[sensor_name].data
  near = (data.distances >= 0) & (torch.norm(data.hit_pos_w[..., :2] - centre[:, None], dim=-1) < reach)
  top = torch.where(near, data.hit_pos_w[..., 2], torch.full_like(data.distances, -1e3)).amax(-1)
  gap = head[:, 2] - _HEAD_RADIUS - top
  return torch.where(near.any(-1), gap, torch.ones_like(gap))


def head_clearance(env: ManagerBasedRlEnv, margin: float = 0.08, sensor_name: str = "terrain_scan",
                   asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """0..1 (use a negative weight): 0 while the head's underside is more than
  `margin` above whatever is under / just ahead of it, rising linearly to 1 at
  contact. Uses the height scan, so it sees rubble pieces too."""
  gap = head_clearance_raw(env, sensor_name=sensor_name, asset_cfg=asset_cfg)
  return ((margin - gap) / margin).clamp(0.0, 1.0)


def _pitch_down(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Nose-down pitch (rad, + = nose down) from the gravity direction in the body."""
  g = env.scene[asset_cfg.name].data.projected_gravity_b
  return torch.asin(g[:, 0].clamp(-1.0, 1.0))


def _slope_down(env: ManagerBasedRlEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Downhill slope (rad, + = ground falls away ahead) of the heightfield
  along the heading, 0.3 m behind -> 0.3 m ahead."""
  asset = env.scene[asset_cfg.name]
  t = env.command_manager.get_term(command_name)
  pos = asset.data.root_link_pos_w[:, :2]
  fwd = _yaw_forward(asset.data.root_link_quat_w)
  g = t.ground_at  # type: ignore[attr-defined]
  return torch.atan((g(pos - 0.3 * fwd) - g(pos + 0.3 * fwd)) / 0.6)


def nose_dive(env: ManagerBasedRlEnv, allow_deg: float = 10.0, scale_deg: float = 10.0,
              command_name: str = "route", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """0..1 (use a negative weight): nose-down pitch beyond the downhill slope
  under the dog + `allow_deg`, reaching 1 at `scale_deg` beyond that. Leaning
  into a descent is free; diving the nose is not. Uphill counts as flat."""
  excess = _pitch_down(env, asset_cfg) - _slope_down(env, command_name, asset_cfg).clamp(min=0.0) \
    - math.radians(allow_deg)
  return (excess / math.radians(scale_deg)).clamp(0.0, 1.0)


def body_height_raw(env: ManagerBasedRlEnv, command_name: str = "route",
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Trunk centre height (m) above the heightfield ground under it."""
  asset = env.scene[asset_cfg.name]
  t = env.command_manager.get_term(command_name)
  pos = asset.data.root_link_pos_w
  return pos[:, 2] - t.ground_at(pos[:, :2])  # type: ignore[attr-defined]


def low_body(env: ManagerBasedRlEnv, target: float = 0.28, band: float = 0.08,
             command_name: str = "route", asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """0..1 (use a negative weight): trunk lower than `target` above the ground,
  reaching 1 at `band` below it. No reward for standing taller: only undoes
  the crouch. (Ground = heightfield; on top of a piece it reads tall: free.)"""
  h = body_height_raw(env, command_name=command_name, asset_cfg=asset_cfg)
  return ((target - h) / band).clamp(0.0, 1.0)
