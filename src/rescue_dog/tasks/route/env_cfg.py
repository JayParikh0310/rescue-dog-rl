"""Stage 2: follow a waypoint route (the drone's plan) across 16 x 16 m tiles.

Stage 2a uses easy terrain (flat / gentle bumps); 2b and 2c swap in rubble
levels with a curriculum. The observation layout defined here is final: later
stages continue training the same brain, so don't change actor inputs.
"""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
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


# --- Stage 2b: rubble levels 0-4 with a curriculum -------------------------

RUBBLE_VARIANTS = 16  # was 8 until Run 4 (more variety against overfitting)
"""Columns of the terrain grid. Each column is an independent random draw of
every level, so a dog changes layout each time it is moved to another tile."""


def rubble_route_terrain_cfg(num_rows: int = 5, num_cols: int = RUBBLE_VARIANTS,
                             seed: int | None = None) -> TerrainGeneratorCfg:
  from rescue_dog.terrains.rubble import RubbleTerrainCfg

  return TerrainGeneratorCfg(
    size=TILE_SIZE,
    border_width=10.0,
    num_rows=num_rows,  # row r = level r (0..4)
    num_cols=num_cols,
    curriculum=True,
    seed=seed,
    sub_terrains={f"rubble_{c}": RubbleTerrainCfg(proportion=1.0, max_level=num_rows - 1)
                  for c in range(num_cols)},
    add_lights=True,
  )


def rescue_go1_rubble_route_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 2b. Same inputs as 2a (continues the 2a brain), rubble tiles,
  level curriculum, plus the fixes from the 2a diagnosis."""
  cfg = rescue_go1_route_env_cfg(play=False)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = rubble_route_terrain_cfg()
  cfg.scene.terrain.max_init_terrain_level = 1  # start on levels 0-1

  cfg.curriculum = {
    "terrain_levels": CurriculumTermCfg(func=mdp.route_terrain_levels,
                                        params={"command_name": "route"}),
  }

  route = cfg.commands["route"]
  assert isinstance(route, mdp.RouteCommandCfg)
  route.max_turn = math.radians(150.0)  # more "waypoint behind me" practice

  cfg.rewards["stall"] = RewardTermCfg(func=mdp.stall, weight=-1.0,
                                       params={"command_name": "route"})
  cfg.terminations["rested_at_goal"] = TerminationTermCfg(
    func=mdp.rested_at_goal, params={"command_name": "route", "hold_s": 3.0}, time_out=True)

  # (A, after the first 2b run) A thigh brushing rubble no longer ends the round
  # (mjlab's rough-terrain rule): on rubble that's normal while climbing. It
  # costs reward instead. Trunk/head contact and falling over still end it.
  # Watch for knee-walking (reward hacking): pose rewards and this penalty
  # should prevent it.
  cfg.terminations.pop("illegal_contact", None)
  cfg.rewards["thigh_collision"] = RewardTermCfg(
    func=vel_mdp.self_collision_cost, weight=-0.5,
    params={"sensor_name": "thigh_ground_touch"})

  # (C) Reward caution: progress pays for speed only up to 1.2 m/s (was 2.0).
  # The first 2b brain sprinted (~1.9 m/s) into level 3-4 rubble and fell.
  cfg.rewards["progress"].params["max_speed"] = 1.2

  # Round 3 of Stage 2b (after the diagnostic video + replay, 2026-12-12):
  # (a) progress-based "no progress" penalty replaces stall (dogs froze with
  #     stall active, and "danced" in place, which stall counted as turning);
  #     no progress for 8 s ends the round as a failure.
  cfg.rewards.pop("stall", None)
  cfg.rewards["no_progress"] = RewardTermCfg(func=mdp.no_progress, weight=-2.0,
                                             params={"command_name": "route", "grace_s": 2.0})
  cfg.terminations["stuck"] = TerminationTermCfg(func=mdp.stuck,
                                                 params={"command_name": "route", "limit_s": 8.0})
  # (b) trip penalty: feet hitting the side of columns/pipes/blocks.
  cfg.rewards["feet_stumble"] = RewardTermCfg(func=mdp.feet_stumble, weight=-1.0,
                                              params={"sensor_name": "feet_ground_contact"})
  # (c) lift the feet higher on rubble (flat-ground default was 10 cm).
  cfg.rewards["foot_clearance"].params["target_height"] = 0.14
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.14
  # (d) less pressure to rush: smaller time penalty, progress paid up to 1.0 m/s.
  cfg.rewards["time_penalty"].weight = -0.25
  cfg.rewards["progress"].params["max_speed"] = 1.0

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.scene.terrain.terrain_generator = rubble_route_terrain_cfg(num_cols=3)
    cfg.scene.terrain.max_init_terrain_level = None
  return cfg


# --- Stage 2b v2: skill curriculum, fresh brain with memory ------------------
# Design: docs/design_skill_curriculum.md (approved 2026-12-12).

SKILL_COLUMNS: tuple[str, ...] = (
  ("rough",) * 3 + ("slopes",) * 3 + ("steps",) * 3 + ("objects",) * 3 + ("mixed",) * 4
)
"""Terrain columns: 3 per single skill, 4 of mixed rubble (the final exam)."""
SKILL_TYPES: tuple[str, ...] = ("rough", "slopes", "steps", "objects", "mixed")
PHASE1_SHARE = {"rough": 0.2, "slopes": 0.2, "steps": 0.2, "objects": 0.2, "mixed": 0.2}
PHASE2_SHARE = {"rough": 0.1125, "slopes": 0.1125, "steps": 0.1125, "objects": 0.1125,
                "mixed": 0.55}
HISTORY_STEPS = 6
"""Body readings from the last 6 control steps (0.12 s) go into the actor."""


def skill_route_terrain_cfg(num_rows: int = 5, columns: tuple[str, ...] = SKILL_COLUMNS,
                            seed: int | None = None) -> TerrainGeneratorCfg:
  """Rows = levels 0..4, columns = skill types. `proportion` sets the phase-1
  share of dogs per column (each type's share split over its columns)."""
  from rescue_dog.terrains.rubble import RubbleTerrainCfg

  per_type = {t: columns.count(t) for t in set(columns)}
  return TerrainGeneratorCfg(
    size=TILE_SIZE,
    border_width=10.0,
    num_rows=num_rows,
    num_cols=len(columns),
    curriculum=True,
    seed=seed,
    sub_terrains={
      f"{t}_{c}": RubbleTerrainCfg(proportion=PHASE1_SHARE[t] / per_type[t],
                                   max_level=num_rows - 1, skill=t)
      for c, t in enumerate(columns)
    },
    add_lights=True,
  )


def rescue_go1_skill_route_env_cfg(play: bool = False, memory: bool = True,
                                   switch_iteration: int = 4000,
                                   early_iteration: int = 1500) -> ManagerBasedRlEnvCfg:
  """Stage 2b v2. Starts from the Stage 2b round-3 setup (rewards, terminations,
  sensors), then: skill columns, two-phase curriculum, short memory, slow and
  careful walking, hard starts.

  memory=False is the "continue" variant: same syllabus, but the actor inputs
  stay exactly as in Stage 2b, so the round-3 brain (model_12546) fits as is."""
  cfg = rescue_go1_rubble_route_env_cfg(play=False)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = skill_route_terrain_cfg()
  # Fresh brain: everyone starts at level 0. Continued brain: levels 0-2
  # (it already handles those at ~90-100%).
  cfg.scene.terrain.max_init_terrain_level = 0 if memory else 2

  cfg.curriculum = {
    "terrain_levels": CurriculumTermCfg(func=mdp.route_terrain_levels,
                                        params={"command_name": "route"}),
    "skill_phase": CurriculumTermCfg(func=mdp.skill_phase, params={
      "columns": SKILL_COLUMNS, "phase2_share": PHASE2_SHARE,
      "switch_iteration": switch_iteration, "early_iteration": early_iteration,
      "early_level": 3.0,
      "steps_per_iteration": 24}),
  }

  # Memory: the actor sees its last HISTORY_STEPS body readings (fresh brain, so
  # the input layout may change here). The critic keeps the current readings.
  if memory:
    actor = cfg.observations["actor"].terms
    for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions"):
      actor[name] = replace(actor[name], history_length=HISTORY_STEPS, flatten_history_dim=True)

  # Slow and careful by design.
  cfg.rewards["progress"].params["max_speed"] = 0.6
  cfg.rewards["time_penalty"].weight = -0.1
  # Explicit speed cost above 0.8 m/s (the progress cap alone did not slow
  # the round-3 brain). -4 * (excess)^2: 1.0 m/s costs 0.16/s, 1.5 m/s ~2/s.
  cfg.rewards["overspeed"] = RewardTermCfg(func=mdp.overspeed, weight=-4.0,
                                           params={"limit": 0.8})
  route = cfg.commands["route"]
  assert isinstance(route, mdp.RouteCommandCfg)
  route.min_avg_speed = 0.4  # route time limits sized for slow walking
  # Less pull towards the standing pose: climbing needs big leg motions.
  cfg.rewards["pose"].weight = 0.2
  # Hard starts: a quarter of the rounds start somewhere along the route
  # (gentle, piece-free ground) instead of on the spawn platform.
  route.hard_start_prob = 0.25

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.scene.terrain.terrain_generator = skill_route_terrain_cfg(columns=SKILL_TYPES)
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.curriculum = {}
    route.hard_start_prob = 0.0
  return cfg


def rescue_go1_skill_cont_route_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Skill curriculum, continuing the Stage 2b round-3 brain (no memory
  inputs). Shorter run, so phase 2 starts at iteration 2500 (or from 1000 if
  the single-skill dogs already average level 3)."""
  return rescue_go1_skill_route_env_cfg(play=play, memory=False,
                                        switch_iteration=2500, early_iteration=1000)


# --- Run 7: finer level ladder + descent practice, continuing round 3 -------
# Decided with Jay 2026-12-12 after the Run 6 diagnosis (docs/log.md):
# slowing down everywhere hurt (more minutes in the rubble per route), the
# uphill gain came with slope practice, and descents + block edges are where
# the dog fails.

LADDER_ROWS: tuple[tuple[int, float, float], ...] = (
  (0, 0.5, 0.2),    # row 0 = level 0
  (1, 0.5, 0.2),    # row 1 = level 1
  (2, 0.5, 0.2),    # row 2 = level 2
  (3, 0.15, 0.55),  # row 3 = "level 2.5": level-3 tile, only 15% level-3 patches
  (3, 0.5, 0.2),    # row 4 = level 3
  (4, 0.25, 0.45),  # row 5 = "level 3.5"
  (4, 0.5, 0.2),    # row 6 = level 4 (the final exam's level 4)
)
LADDER_NAMES = ("0", "1", "2", "2.5", "3", "3.5", "4")
LADDER_COLUMNS: tuple[str, ...] = ("mixed",) * 10 + ("slopes",) * 4 + ("steps", "objects")
LADDER_SHARE = {"mixed": 0.65, "slopes": 0.25, "steps": 0.05, "objects": 0.05}


def ladder_route_terrain_cfg(columns: tuple[str, ...] = LADDER_COLUMNS,
                             seed: int | None = None) -> TerrainGeneratorCfg:
  """7 rows (levels 0, 1, 2, 2.5, 3, 3.5, 4) x skill columns. Each column's
  `proportion` = its skill's share of dogs (dogs keep their column)."""
  from rescue_dog.terrains.rubble import RubbleTerrainCfg

  per_type = {t: columns.count(t) for t in set(columns)}
  return TerrainGeneratorCfg(
    size=TILE_SIZE,
    border_width=10.0,
    num_rows=len(LADDER_ROWS),
    num_cols=len(columns),
    curriculum=True,
    seed=seed,
    sub_terrains={
      f"{t}_{c}": RubbleTerrainCfg(proportion=LADDER_SHARE[t] / per_type[t], max_level=4,
                                   skill=t, row_plan=LADDER_ROWS)
      for c, t in enumerate(columns)
    },
    add_lights=True,
  )


def rescue_go1_ladder_route_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Run 7. Round-3 setup (same brain inputs, continues model_12546) with:
  finer levels, mostly mixed rubble plus slope practice, descent / climb hard
  starts, a speed cost only above 1.2 m/s, and falls costing more than pauses."""
  cfg = rescue_go1_rubble_route_env_cfg(play=False)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = ladder_route_terrain_cfg()
  cfg.scene.terrain.max_init_terrain_level = 4  # rows 0-3 (levels 0-2.5): known ground

  # Round-3 speed settings stay (progress paid up to 1.0 m/s, time penalty
  # -0.25); only real sprinting costs (Run 6: a 0.8 m/s limit hurt).
  cfg.rewards["overspeed"] = RewardTermCfg(func=mdp.overspeed, weight=-4.0,
                                           params={"limit": 1.2})
  # Kept from Run 6 (came with its better climbing): less pull to the
  # standing pose, route time limits sized for 0.4 m/s.
  cfg.rewards["pose"].weight = 0.2
  route = cfg.commands["route"]
  assert isinstance(route, mdp.RouteCommandCfg)
  route.min_avg_speed = 0.4
  # Falls cost more than pauses: crash +10 on top of the termination penalty
  # (fall = 20); no-progress -1.5/s after 3 s (stuck after 8 s = 17.5).
  cfg.rewards["crash"] = RewardTermCfg(func=mdp.crash_penalty, weight=-10.0)
  cfg.rewards["no_progress"].weight = -1.5
  cfg.rewards["no_progress"].params["grace_s"] = 3.0
  # Hard starts: 30% of rounds; of those 40% on a mound top facing down,
  # 20% at a mound foot facing up, 40% anywhere (now allowed near pieces).
  route.hard_start_prob = 0.3
  route.hard_start_downhill = 0.4
  route.hard_start_uphill = 0.2
  route.hard_start_clear = 0.25

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.scene.terrain.terrain_generator = ladder_route_terrain_cfg(columns=("mixed", "slopes"))
    cfg.scene.terrain.max_init_terrain_level = None
    route.hard_start_prob = 0.0
  return cfg


MEMORY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")


def apply_memory_inputs(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Run 8 brain inputs on top of the round-3 layout: the actor sees its last
  HISTORY_STEPS body readings (lets it work out its own speed, notice a slip or
  a trip) and both actor and critic get `stuck_time` (seconds without
  progress). Also used by the eval / video scripts (`--memory`) so they can
  run Run 8 brains on any terrain."""
  actor = cfg.observations["actor"].terms
  critic = cfg.observations["critic"].terms
  for name in MEMORY_TERMS:
    actor[name] = replace(actor[name], history_length=HISTORY_STEPS, flatten_history_dim=True)
  for group in (actor, critic):
    group["stuck_time"] = ObservationTermCfg(func=mdp.stuck_time, params={"command_name": "route"})
  return cfg


def rescue_go1_memory_route_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Run 8. Run 7's ladder setup, continuing the Run 7 brain, plus:
  memory + stuck timer as inputs (the new inputs start with zero weights, see
  runner.SurgeryRunner), and a lower speed limit (0.8 m/s) only on descents
  and at crests (1.2 m/s elsewhere). The longer outlook (gamma 0.995) is in
  rl_cfg."""
  cfg = rescue_go1_ladder_route_env_cfg(play=play)
  apply_memory_inputs(cfg)
  cfg.rewards["overspeed"] = RewardTermCfg(func=mdp.overspeed_crest, weight=-4.0,
                                           params={"limit": 1.2, "crest_limit": 0.8})
  return cfg


def rescue_go1_headup_route_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Run 9, "keep your head up". Run 8's setup (same brain inputs, continues
  Run 8's model_27544) plus, after the body-hit probe (2026-12-15: ~80% of
  body hits are the head, touched from below while ~20 deg nose-down and
  crouched): three warning penalties that act *before* a touch, and more
  practice on the top rows."""
  cfg = rescue_go1_memory_route_env_cfg(play=play)
  r = cfg.rewards
  # Head underside within 10 cm of ground/piece under or just ahead: up to -2/s.
  # (Pre-check with the Run 8 brain: on in 84% of the 0.5 s before body hits,
  # ~3-6% of normal walking; 8 cm gave only ~0.06 s of warning.)
  r["head_clearance"] = RewardTermCfg(func=mdp.head_clearance, weight=-2.0,
                                      params={"margin": 0.10})
  # Nose more than 10 deg below the descent angle: up to -1/s (full at 20 deg).
  r["nose_dive"] = RewardTermCfg(func=mdp.nose_dive, weight=-1.0,
                                 params={"allow_deg": 10.0, "scale_deg": 10.0})
  # Trunk below 0.25 m above the ground: up to -1/s (full at 0.17 m). (Run 8
  # walks at median 0.31 m; a 0.27 m target was active 25% of normal walking.)
  r["low_body"] = RewardTermCfg(func=mdp.low_body, weight=-1.0,
                                params={"target": 0.25, "band": 0.08})
  if not play:
    # Graduates (promoted off level 4) go to rows 3.5-4, not a random row.
    cfg.curriculum["terrain_levels"].params["graduate_min_row"] = 5
  return cfg


def rescue_go1_practice_only_route_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Run 9 ablation: Run 8's setup plus ONLY Run 9's curriculum change
  (graduates kept on rows 3.5-4), no head-up penalties. Same start brain
  (Run 8's model_27544), same length, so the difference to Run 9 shows what
  the penalties added on top of the extra hard-level practice."""
  cfg = rescue_go1_memory_route_env_cfg(play=play)
  if not play:
    cfg.curriculum["terrain_levels"].params["graduate_min_row"] = 5
  return cfg


# --- Stage 3a: slippery ground, payload, motor strength (design_stage3.md) ---

STAGE3_HISTORY = 15
"""Stage 3 body memory: last 15 control steps (0.3 s, about one step of the
gait) instead of 6, so a foot slipping over a whole step can be felt."""


def apply_stage3_inputs(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Stage 3 brain inputs: Run 8 inputs with a 0.3 s memory; the critic also
  gets each foot's true grip and the payload (privileged). Used by the eval /
  video scripts too (`--stage3`)."""
  apply_memory_inputs(cfg)
  actor = cfg.observations["actor"].terms
  for name in MEMORY_TERMS:
    actor[name] = replace(actor[name], history_length=STAGE3_HISTORY, flatten_history_dim=True)
  critic = cfg.observations["critic"].terms
  critic["foot_friction"] = ObservationTermCfg(func=mdp.foot_friction)
  critic["payload"] = ObservationTermCfg(func=mdp.payload)
  return cfg


def apply_slippery(cfg: ManagerBasedRlEnvCfg, start_level: float = 0.0,
                   adaptive: bool = True) -> ManagerBasedRlEnvCfg:
  """Round grip redrawn at every reset + wet patches applied every step
  (replaces mjlab's grip drawn once per dog). adaptive=False keeps the
  slippery level fixed at start_level (exams)."""
  from mjlab.managers.event_manager import EventTermCfg

  ev = cfg.events
  ev.pop("foot_friction_slide", None)  # spin/roll stay (they keep geom_friction per-world)
  ev["slippery_reset"] = EventTermCfg(func=mdp.slippery_reset, mode="reset",
                                      params={"start_level": start_level})
  ev["wet_patches"] = EventTermCfg(func=mdp.wet_patch_friction, mode="step",
                                   params={"start_level": start_level})
  if adaptive:
    cfg.curriculum["slippery"] = CurriculumTermCfg(func=mdp.slippery_level,
                                                   params={"start_level": start_level})
  return cfg


def rescue_go1_slippery_route_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 3a. Run 9's setup (continues Run 9's model_33543) plus: grip
  redrawn every round and wet patches, with a slippery level that rises as
  the dogs succeed; payload 0-2 kg and motor strength +-10% per dog; 0.3 s
  memory; critic sees the true grip and payload."""
  from mjlab.envs.mdp import dr
  from mjlab.managers.event_manager import EventTermCfg

  cfg = rescue_go1_headup_route_env_cfg(play=play)
  apply_stage3_inputs(cfg)
  apply_slippery(cfg, start_level=1.0 if play else 0.0, adaptive=not play)
  cfg.events["payload"] = EventTermCfg(
    func=dr.body_mass, mode="startup",
    params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk",)),
            "operation": "add", "ranges": (0.0, 2.0)})
  cfg.events["motor_strength"] = EventTermCfg(
    func=dr.pd_gains, mode="startup",
    params={"kp_range": (0.9, 1.1), "kd_range": (0.9, 1.1)})
  return cfg
