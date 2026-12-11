# Training log

One entry per training run: date, task, settings, iterations, time, results,
what changed.

## Run 0: flat-ground walking baseline (built-in mjlab task)

- **Date:** 2026-12-10
- **Task:** `Mjlab-Velocity-Flat-Unitree-Go1` (mjlab built-in, velocity tracking)
- **Run:** `~/mjlab/logs/rsl_rl/go1_velocity/2026-12-10_19-20-05`
- **Settings:** 1024 envs, PPO (rsl_rl defaults for Go1), `--agent.save-interval 2`
- **Iterations / time:** 1800 iterations, ~19 min (~37–38k steps/s, ~0.65 s/iter)
- **Results:** final mean reward ≈ 91, episode length 1000/1000, 0 falls.
- **Video:** `Walking_And_Moving.mp4` via `record_timelapse.py` (CCTV style, 9 dogs).
  Nit: near fence corner and closest dog cut off at the bottom of the frame.
- **Notes:** an earlier run `2026-12-10_17-50-55` (save interval 50) also exists.
  Serves as the "does the setup work" baseline before our own tasks.

## Run 1: Stage 1 test, A->B on easy terrain (our first own task)

- **Date:** 2026-12-11
- **Task:** `RescueDog-Goal-Easy-Go1` (A->B goal reaching, 5–8 m, half flat
  tiles, half gentle 0–5 cm bumps, random start heading, random pushes)
- **Run:** `logs/rsl_rl/rescue_go1_goal/2026-12-11_09-05-30_stage1_test`
- **Settings:** 1024 envs, PPO (Go1 defaults: 512-256-128 ELU, lr 1e-3
  adaptive, 24 steps/env/iter), trained from scratch, `--agent.save-interval 2`
  (351 checkpoints, ~1.6 GB). Rewards: progress 3.0, reach_goal 15,
  stand_at_goal 1.0, time_penalty -0.5, heading 0.3, termination -10, plus the
  Go1 velocity task's style terms (pose weight 0.5).
- **Iterations / time:** 700 iterations, 12.0 min, ~24–25k steps/s
  (1.0 s/iter; slower than flat walking's 0.65 s because of the height scan
  and contact sensors).
- **Results during training (with pushes):** success 0% (it. 50) -> 23% (100)
  -> 69% (200) -> 83% (699). Learning is a sharp jump around it. 80–200:
  first the dogs learn to stand still (avoid the fall penalty), then discover
  that walking to B pays.
- **Evaluation of model_699 (256 dogs, no pushes, no obs noise):** 91–94%
  reach B on the first try, 1–2% fall, median 2.7 s to cover 5–8 m
  (~2.4 m/s: it sprints, driven by the time penalty), 95% are standing still
  within 0.5 m of B at 18 s (median 0.13 m).
- **Videos:** `videos/stage1_test_course_cctv.mp4` (first version: 20 dogs
  squeezed into 3.6 m looked like a pile at the finish; diagonal camera),
  `videos/stage1_test_course_cctv_v2.mp4` (16 dogs across 5 m, side camera,
  more video time during the learning jump, training-style action noise,
  staggered respawns).
- **Observations / issues:**
  - Course is too short and straight to need any detours: a good policy just
    sprints in a straight line. Fixed by design in Stage 2 (waypoint chains +
    terrain).
  - Sprinting at 2.4 m/s may be risky on rubble; watch it in Stage 2.
  - A 10-iteration smoke-test run (`*_smoke`) is also in the log folder.

## Run 2: Stage 2a test, waypoint routes on easy terrain

- **Date:** 2026-12-11
- **Task:** `RescueDog-Route-Easy-Go1`: routes of 2–5 waypoints (segments
  3–6 m, turns up to 100°, 6–30 m total) inside 16 x 16 m tiles, half flat,
  half gentle bumps; spawn at the tile centre, random heading; random pushes.
  Per-route time limit = length / 0.6 m/s + 8 s.
- **Run:** `logs/rsl_rl/rescue_go1_route/2026-12-11_14-09-54_stage2a_test`
- **New in this stage (final input layout, 593 actor inputs):** current and
  next waypoint + "is final" flag, route time left, ground scan extended
  forward (3.0 x 1.6 m, 527 rays, sees ~2.3 m ahead), 18 upward "ceiling"
  rays for overhangs. Rewards: route progress (potential = distance left
  along the route), +3 per intermediate waypoint, +15 at the final one,
  stand at the final one, time penalty, heading to the current waypoint.
- **Settings:** 1024 envs, PPO Go1 defaults, from scratch, save every 2.
- **Iterations / time:** 550 iterations, 11 min 56 s, ~16–17k steps/s
  (1.5 s/iter, about 50% slower than Stage 1 because of the bigger scan).
  GPU memory 3.8 GB. **GPU was power-capped at 25 W** during this run.
- **Results during training (with pushes):** route finished 0% (it. 100) ->
  5% (150) -> 44% (200) -> 67% (300) -> 78% (549); share of route completed
  84% at the end.
- **Evaluation of model_549 (512 routes, no pushes, no obs noise):** 88%
  finish the whole route, 3% fail (fall / leave route), 10% run out of time;
  median 6.3 s per route (~2.25 m/s along the route, 1.85 m/s walking speed).
  Same success for 2, 3, 4 and 5 waypoints (85–91%).
- **Video:** `videos/stage2a_test_routes.mp4` (top-down route video
  prototype: 8 coloured dogs, own coloured routes, rings, beacons).
- **Open questions:** what the 10% "ran out of time" dogs do (suspected:
  circling a waypoint they keep missing); still sprinting.
