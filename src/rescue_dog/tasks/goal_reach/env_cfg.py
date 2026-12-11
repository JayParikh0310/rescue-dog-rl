"""Stage 1: Unitree Go1 walks from A to a survivor at B on easy terrain.

Built on mjlab's Go1 rough-terrain velocity task, which already provides the
robot, the height scan, foot sensors, contact sensors, domain randomisation and
the style rewards. We replace the velocity command with an A->B goal.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.tasks.velocity.config.go1.env_cfgs import unitree_go1_rough_env_cfg
from mjlab.terrains.config import flat, random_rough
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp

# Course geometry (see mdp/goal_command.py). A tile is 12 m along the course
# and 6 m wide; A sits 2 m from the tile's start edge.
TILE_SIZE = (12.0, 6.0)
START_OFFSET_X = -4.0


def easy_terrain_cfg() -> TerrainGeneratorCfg:
  """Half flat tiles, half gently bumpy (0-5 cm, smooth undulations)."""
  return TerrainGeneratorCfg(
    size=TILE_SIZE,
    border_width=10.0,
    num_rows=8,
    num_cols=16,
    curriculum=False,
    sub_terrains={
      "flat": flat(proportion=0.5),
      "gentle_bumps": random_rough(
        proportion=0.5,
        noise_range=(0.0, 0.05),
        noise_step=0.01,
        downsampled_scale=0.4,
      ),
    },
    add_lights=True,
  )


def rescue_go1_goal_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go1_rough_env_cfg(play=False)

  # Terrain and episode
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = easy_terrain_cfg()
  cfg.scene.terrain.max_init_terrain_level = None
  cfg.curriculum = {}  # Stage 1 has no curriculum (it is the ablation baseline).
  cfg.episode_length_s = 20.0

  # Command: the A->B course replaces the velocity command
  cfg.commands = {
    "goal": mdp.GoalCommandCfg(start_offset_x=START_OFFSET_X, debug_vis=True)
  }

  # Spawn at A, facing a random direction (it must learn to turn towards B).
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (START_OFFSET_X - 0.2, START_OFFSET_X + 0.2),
    "y": (-0.75, 0.75),
    "z": (0.01, 0.05),
    "yaw": (-math.pi, math.pi),
  }

  # Observations
  actor = cfg.observations["actor"].terms
  critic = cfg.observations["critic"].terms
  # A real Go1 can't measure its own speed reliably: actor doesn't get it,
  # the critic keeps the true value as privileged information.
  del actor["base_lin_vel"]
  del actor["command"]
  del critic["command"]
  goal_obs = ObservationTermCfg(
    func=mdp.goal_position_b, params={"command_name": "goal"},
    noise=Unoise(n_min=-0.05, n_max=0.05),
  )
  actor["goal"] = goal_obs
  actor["time_left"] = ObservationTermCfg(func=mdp.time_left)
  critic["goal"] = ObservationTermCfg(
    func=mdp.goal_position_b, params={"command_name": "goal"}
  )
  critic["time_left"] = ObservationTermCfg(func=mdp.time_left)

  # Rewards
  r = cfg.rewards
  del r["track_linear_velocity"]
  del r["track_angular_velocity"]
  # Style terms switch between "moving" and "standing" using the goal
  # command's motion intent (towards B while travelling, zero at B).
  for name in ("pose", "air_time", "foot_clearance", "foot_swing_height",
               "foot_slip", "soft_landing"):
    r[name].params["command_name"] = "goal"
  r["pose"].weight = 0.5

  r["progress"] = RewardTermCfg(func=mdp.progress, weight=3.0,
                                params={"command_name": "goal", "max_speed": 2.0})
  r["reach_goal"] = RewardTermCfg(func=mdp.reach_goal, weight=15.0,
                                  params={"command_name": "goal"})
  r["stand_at_goal"] = RewardTermCfg(func=mdp.stand_at_goal, weight=1.0,
                                     params={"command_name": "goal"})
  r["time_penalty"] = RewardTermCfg(func=mdp.time_penalty, weight=-0.5,
                                    params={"command_name": "goal"})
  r["heading_to_goal"] = RewardTermCfg(func=mdp.heading_to_goal, weight=0.3,
                                       params={"command_name": "goal"})
  r["termination"] = RewardTermCfg(func=mdp.termination_penalty, weight=-10.0)

  # Terminations (anything except time_out counts as failure and is penalised)
  t = cfg.terminations
  t["fell_over"] = TerminationTermCfg(
    func=vel_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
  )
  t["trunk_contact"] = TerminationTermCfg(
    func=vel_mdp.illegal_contact, params={"sensor_name": "trunk_ground_touch"}
  )
  t["left_corridor"] = TerminationTermCfg(
    func=mdp.left_corridor, params={"command_name": "goal", "max_distance": 2.0}
  )
  # Already present from the reference: time_out, out_of_terrain_bounds,
  # illegal_contact (thighs touching the ground).

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    gen = cfg.scene.terrain.terrain_generator
    assert gen is not None
    gen.num_rows, gen.num_cols = 4, 4

  return cfg
