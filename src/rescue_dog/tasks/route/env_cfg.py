"""Stage 2: follow a waypoint route (the drone's plan) across 16 x 16 m tiles.

Stage 2a uses easy terrain (flat / gentle bumps); 2b and 2c swap in rubble
levels with a curriculum. The observation layout defined here is final: later
stages continue training the same brain, so don't change actor inputs.
"""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import GridPatternCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.tasks.velocity.config.go1.env_cfgs import unitree_go1_rough_env_cfg
from mjlab.terrains.config import flat, random_rough
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp

TILE_SIZE = (16.0, 16.0)


def easy_route_terrain_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=TILE_SIZE,
    border_width=10.0,
    num_rows=6,
    num_cols=10,
    curriculum=False,
    sub_terrains={
      "flat": flat(proportion=0.5),
      "gentle_bumps": random_rough(
        proportion=0.5, noise_range=(0.0, 0.05), noise_step=0.01, downsampled_scale=0.4,
      ),
    },
    add_lights=True,
  )


def rescue_go1_route_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go1_rough_env_cfg(play=False)

  # Terrain and episode (each route has its own, shorter time limit).
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = easy_route_terrain_cfg()
  cfg.scene.terrain.max_init_terrain_level = None
  cfg.curriculum = {}
  cfg.episode_length_s = 60.0

  # Sensors: ground scan extended forward (sees edges ~2.3 m ahead) and an
  # upward "ceiling" scan for overhangs (Stage 2c crawling).
  sensors = []
  for s in cfg.scene.sensors or ():
    if s.name == "terrain_scan":
      assert isinstance(s, RayCastSensorCfg)
      s = replace(s, pattern=GridPatternCfg(size=(3.0, 1.6), resolution=0.1, offset=(0.8, 0.0)))
    sensors.append(s)
  sensors.append(RayCastSensorCfg(
    name="ceiling_scan",
    frame=replace(next(s for s in sensors if s.name == "terrain_scan").frame),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.0, 0.4), resolution=0.2, offset=(0.1, 0.0),
                           direction=(0.0, 0.0, 1.0)),
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=False,
  ))
  cfg.scene.sensors = tuple(sensors)

  cfg.commands = {"route": mdp.RouteCommandCfg(debug_vis=True)}

  # Spawn at the tile centre (A), random heading.
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (0.01, 0.05), "yaw": (-math.pi, math.pi),
  }

  # Observations (final layout). Actor has no true body speed (critic does).
  actor = cfg.observations["actor"].terms
  critic = cfg.observations["critic"].terms
  for group in (actor, critic):
    group.pop("command", None)
  del actor["base_lin_vel"]
  actor["waypoints"] = ObservationTermCfg(
    func=mdp.waypoints_b, params={"command_name": "route"},
    noise=Unoise(n_min=-0.05, n_max=0.05))
  actor["time_left"] = ObservationTermCfg(func=mdp.route_time_left)
  actor["ceiling"] = ObservationTermCfg(
    func=mdp.ray_distances, params={"sensor_name": "ceiling_scan"},
    noise=Unoise(n_min=-0.02, n_max=0.02))
  critic["waypoints"] = ObservationTermCfg(func=mdp.waypoints_b, params={"command_name": "route"})
  critic["time_left"] = ObservationTermCfg(func=mdp.route_time_left)
  critic["ceiling"] = ObservationTermCfg(func=mdp.ray_distances,
                                         params={"sensor_name": "ceiling_scan"})

  # Rewards
  r = cfg.rewards
  del r["track_linear_velocity"]
  del r["track_angular_velocity"]
  for name in ("pose", "air_time", "foot_clearance", "foot_swing_height",
               "foot_slip", "soft_landing"):
    r[name].params["command_name"] = "route"
  r["pose"].weight = 0.5
  r["progress"] = RewardTermCfg(func=mdp.route_progress, weight=3.0,
                                params={"command_name": "route", "max_speed": 2.0})
  r["waypoint_bonus"] = RewardTermCfg(func=mdp.waypoint_bonus, weight=3.0,
                                      params={"final": False, "command_name": "route"})
  r["reach_goal"] = RewardTermCfg(func=mdp.waypoint_bonus, weight=15.0,
                                  params={"final": True, "command_name": "route"})
  r["stand_at_goal"] = RewardTermCfg(func=mdp.stand_at_final, weight=1.0,
                                     params={"command_name": "route"})
  r["time_penalty"] = RewardTermCfg(func=mdp.route_time_penalty, weight=-0.5,
                                    params={"command_name": "route"})
  r["heading"] = RewardTermCfg(func=mdp.heading_to_waypoint, weight=0.3,
                               params={"command_name": "route"})
  r["termination"] = RewardTermCfg(func=mdp.termination_penalty, weight=-10.0)

  # Terminations (failures are penalised; time-outs are not)
  t = cfg.terminations
  t["fell_over"] = TerminationTermCfg(
    func=vel_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})
  t["trunk_contact"] = TerminationTermCfg(
    func=vel_mdp.illegal_contact, params={"sensor_name": "trunk_ground_touch"})
  t["off_route"] = TerminationTermCfg(
    func=mdp.off_route, params={"command_name": "route", "max_distance": 2.0})
  t["route_time_out"] = TerminationTermCfg(
    func=mdp.route_time_out, params={"command_name": "route"}, time_out=True)

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None
    gen.num_rows, gen.num_cols = 3, 3

  return cfg
