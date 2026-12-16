from rescue_dog.tasks.goal_reach.mdp.rewards import termination_penalty

from .curriculums import route_terrain_levels, skill_phase
from .observations import ray_distances, route_time_left, stuck_time, waypoints_b
from .rewards import (
  crash_penalty,
  body_height_raw,
  feet_stumble,
  head_clearance,
  head_clearance_raw,
  heading_to_waypoint,
  low_body,
  no_progress,
  nose_dive,
  overspeed,
  overspeed_crest,
  route_progress,
  route_time_penalty,
  stall,
  stand_at_final,
  waypoint_bonus,
)
from .route_command import RouteCommand, RouteCommandCfg
from .slippery import foot_friction, payload, slippery_level, slippery_reset, wet_patch_friction
from .terminations import off_route, rested_at_goal, route_time_out, stuck

__all__ = [
  "crash_penalty",
  "RouteCommand",
  "RouteCommandCfg",
  "body_height_raw",
  "feet_stumble",
  "foot_friction",
  "payload",
  "slippery_level",
  "slippery_reset",
  "wet_patch_friction",
  "head_clearance",
  "head_clearance_raw",
  "low_body",
  "nose_dive",
  "heading_to_waypoint",
  "no_progress",
  "off_route",
  "overspeed",
  "overspeed_crest",
  "rested_at_goal",
  "route_terrain_levels",
  "skill_phase",
  "ray_distances",
  "route_progress",
  "route_time_left",
  "route_time_out",
  "route_time_penalty",
  "stall",
  "stand_at_final",
  "stuck",
  "stuck_time",
  "termination_penalty",
  "waypoint_bonus",
  "waypoints_b",
]
