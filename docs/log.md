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

### Run 2 follow-up: why 10% of routes ran out of time (diagnosis, no training)

- Ran model_549 on 512 routes and recorded the last 5 s of every timed-out dog.
- **No-noise mode:** 9% timed out. **All of them stood completely still**,
  upright and not stuck, about 3 m from a waypoint that was almost straight
  behind them (median 161°). Turning left or right looks equally good, and the
  deterministic brain ends up doing neither.
- **With training noise:** 0% timed out (the noise breaks the tie) but 16%
  failed. The brain is still noisy: action std went 1.00 → 0.81 (iteration 100)
  → back up to 1.01 (iteration 500). It never settled, so it isn't converged.
- **Fixes (in 2b):** entropy 0.01 → 0.005, stall penalty, turns up to 150°,
  and always report both evaluation modes.

## Rubble check before Stage 2b (2026-12-11, no training)

- `scripts/rubble_gallery.py --checkpoint <2a model_549>` → `videos/rubble_check/`.
- Terrain stats (20 tiles per level, `terrain_stats.txt`): tallest point
  0.05 / 0.10 / 0.17 / 0.25 / 0.38 m for levels 0–4. Every tile is fully
  reachable from the centre with steps ≤ 0.30 m. With only "easy" steps
  (≤ 0.12 m) 88% of a level-4 tile is reachable, so detours exist but don't
  cover everything.
- 2a brain (never saw rubble), 3 dogs per level for 30 s: reached the survivor
  6 / 5 / 1 / 2 / 1 times on levels 0–4; fell 0 / 0 / 1 / 12 / 12 times.
  Levels 0–1 are already fine; 3–4 are where it has to learn.

## Rubble v2 and its checks (2026-12-11, no training)

Jay reviewed v1 (flat-topped slabs on flat ground) and asked for real-looking
rubble. v2 = debris piles, rough floor everywhere, step caps 6/10/14/18/22 cm,
real 3D pieces from level 2, grey concrete. Checked with
`scripts/rubble_gallery.py` (-> `videos/rubble_check/`).

**Speed test (3D pieces):** 18.7k -> 16.6k simulation steps/s at 1024 dogs
(-11%), no contact overflow, GPU memory unchanged. Kept.

**Bugs found and fixed along the way:**
| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | Walls up to 33 cm at tile borders (level 4) | piles squashed to 0 within the last 30 cm | piles fade out over the last 1.5 m |
| 2 | Some 3D pieces pink/green | colour jitter per RGB channel | brightness-only jitter |
| 3 | Close-up labels said 23–36 cm steps | measured height range over 35 cm, then to the pole spot | measure the true single step |
| 4 | Level 1 too hard for the 2a brain (48%, gate fail) | rough floor new to it | level-1 piles 0.10–0.30 m, chunks <= 5 cm (-> 70–74%) |
| 5 | Dog started in a pit on levels 3–4 (ground 35–50 cm higher 3 m away, 32–36° walls); 2a dogs fell within 0.36 s | spawn area forced down to 0 | level spot ON TOP of the pile, blended over 3 m |
| 6 | After fix 5: ledges up to 1.24 m between tiles | each tile shifted so its spawn sat at 0 | no shifting; tile origin z = spawn height (seams <= 2 cm) |
| 7 | Dark speckled squares in low-angle renders | shadow-map noise on rough ground (gone with shadows off) | cosmetic only; tune lighting for showcase videos |

**Final check (seed 7, 20 tiles per level for stats):**
- Biggest single step (99.99% / max): 5/6, 9/11, 13/16, 17/22, 21/26 cm for
  levels 0–4 (caps 6/10/14/18/22; the max is rare overlapping pieces).
- Pile height 0.19 / 0.36 / 0.80 / 1.10 / 1.57 m; 3D pieces 0/0/8/14/19 per tile.
- Every tile 100% reachable from the centre with steps <= 30 cm; seams <= 2 cm.
- Stage 2a brain (24 dogs per level, 45 s): reached survivor 93% / 73% / 29% /
  0% / 0% on levels 0–4. Gate (levels 0–1 > 50%): PASS.
- Rendering the check is slow on the capped GPU (~15 min, mostly the walk-test
  clip); training doesn't render.

## Run 3: Stage 2b, rubble levels 0–4 with curriculum (2026-12-11)

- **Task:** `RescueDog-Route-Rubble-Go1` (rubble v2, 5 levels x 8 variants,
  curriculum: promote on finished route, demote under 50%; 3 s end at the
  survivor; stall penalty; entropy 0.005; turns up to 150°).
- **Start:** continued the Stage 2a brain (`model_549`), copied to
  `logs/rsl_rl/rescue_go1_rubble/stage2a_start/`.
- **Run:** `logs/rsl_rl/rescue_go1_rubble/2026-12-11_17-38-54_stage2b`,
  iterations 549 -> 3548 (3,000 new), 1024 dogs, save every 5 (601
  checkpoints, 6.5 GB). **70 min**, ~18k steps/s (1.35 s/iteration, faster
  than the 1.9 s estimate). Terrain seed 7270 (from env seed 42).
- **Curriculum (figure `docs/figures/stage2b_level_distribution.png`):**
  mean level 0.26 -> 1.09 (it. 624) -> 1.80 (1029) -> 2.23 (1506) -> 2.64
  (3548). Final shares: L0 0%, L1 4%, L2 37%, L3 49%, L4 10% (still rising).
- **Action noise:** 1.00 -> 0.81, steadily down (the entropy fix worked; in 2a
  it drifted back to 1.0).
- **Evaluation** (`scripts/eval_levels.py`, 48 dogs per level, 90 s,
  no pushes; CSV `docs/results/stage2b_eval.csv`). Reached survivor:

  | Level | 2a brain (before) | 2b, training tiles | 2b, unseen tiles (3 seeds) | 2b with noise, unseen |
  |---|---|---|---|---|
  | 0 | 95% | 100% | 100 / 100 / 100% | 99% |
  | 1 | 67% | 100% | 100 / 100 / 100% | 99% |
  | 2 | 13% | 82% | 64 / 77 / 80% | 60% |
  | 3 | 1% | 35% | 30 / 33 / 33% | 24% |
  | 4 | 0% | 7% | 3 / 6 / 11% | 3% |

  Median ~6–7 s per route at ~2.0–2.3 m/s (1.6–1.9 m/s on levels 3–4).
- **Overfitting test:** unseen tiles score close to the training tiles
  (level 2: 74% average vs 82%; level 3: 32% vs 35%; level 4: 7% vs 7%); the
  spread between unseen seeds (64–80% on level 2) is as large as the gap, so
  there's no clear sign of memorising.
- **Why rounds fail on levels 3–4 (final brain, no noise):** level 3: thigh
  touching rubble 26, fell over 13, trunk/head contact 9, out of time 12;
  level 4: fell over 60, thigh contact 56, trunk/head 31. Thigh contact ends
  the round (mjlab's rough-terrain rule), which may be too strict on rubble.
- **Still sprinting** (~1.9 m/s) into level 3–4 rubble.

## Run 4: Stage 2b continued, thigh penalty + speed cap (2026-12-12, 00:53–02:23 IST)

- **Changes (env_cfg.py, rubble task only):** (A) thigh touching rubble no
  longer ends the round, it costs reward (`thigh_collision`, weight −0.5);
  (C) progress reward pays for speed only up to 1.2 m/s (was 2.0).
- **Run:** `logs/rsl_rl/rescue_go1_rubble/2026-12-11_19-24-01_stage2b_cont`,
  resumed from `model_3548`, iterations 3548 -> 6547 (B: 3,000 more), 73 min,
  ~14k steps/s. Overnight script `logs/overnight_2b_cont.sh`, no interruptions.
- **Training end:** mean level 2.64 -> 2.99; level 3 52%, level 4 26%
  (was 10%); action std 0.81 -> 0.69. Thigh penalty tiny (−0.002 per step),
  so no sign of knee-walking.
- **Evaluation** (reached survivor, no noise):

  | Level | Run 3 training tiles | **Run 4 training tiles** | Run 4 unseen (3 seeds) | Run 4 with noise, unseen |
  |---|---|---|---|---|
  | 0 | 100% | 100% | 100 / 100 / 100% | 100% |
  | 1 | 100% | 99% | 100 / 100 / 99% | 100% |
  | 2 | 82% | **91%** | 73 / 85 / 91% | 77% |
  | 3 | 35% | **58%** | 45 / 49 / 46% | 42% |
  | 4 | 7% | **13%** | 7 / 13 / 19% | 8% |

  Median speed fell from ~2.1 to ~1.7 m/s (1.4 on level 4); routes take
  ~8 s instead of ~6.5 s. Fails dropped, but more rounds now run out of time
  (16–27% on levels 3–4): dogs get stuck rather than fall.
- **Generalisation:** unseen level 3 is 47% vs 58% on training tiles, a wider
  gap than in Run 3 (32% vs 35%). Some fitting to the training layouts is
  starting at level 3; worth watching.

### Diagnostic video of the Run 4 brain (2026-12-12)

`videos/diagnostic/stage2b_cont_levels234.mp4` (`scripts/record_diagnostic.py`,
unseen seed 2027, 3 dogs per level, 75 s, 12.8 min render at low priority).
Rounds ended: L2 reached 19 / fell 1; L3 reached 6 / fell 3 / out of time 1;
L4 reached 2 / fell 4 / body hit 2 / out of time 3. Gait looks normal (no
knee-walking). Several falls happen on or next to the thin 3D slabs and
beams; the height scan does see them (rubble pieces are geom group 0, the
scan's group), but with 10 cm ray spacing their edges are coarse.
Temporary: delete once the final 2b video exists.

### Replay check of the stuck dogs (2026-12-12)

Re-ran the diagnostic scenario without rendering and measured the level-4
dogs every 0.5 s (scratch scripts, not kept). GPU physics isn't
bit-reproducible, so runs drift apart after ~10 s, but the same behaviours
come back:
- **Freezing on flat ground:** yellow (and blue in one run) stood still for
  15+ s, all four feet down, normal body height, nothing taller than 13 cm
  ahead, the nearest 3D piece 2.6 m away, waypoint 6 m away at ~30–50°. The
  `stall` penalty *was* active (−1/s) and didn't break it. This is the
  deterministic "fixed point" freeze from 2a, back again. Matches the eval:
  timeouts on L3/L4 drop from 16–27% (no noise) to 8–10% (with noise).
- **Dancing in place:** red jittered for ~6 s (speed 0.3–0.5 m/s, yaw rate
  swinging ±1–2 rad/s) with the waypoint ~100° to the side and flat ground
  ahead, getting no closer. The yaw-rate swings count as "turning", so the
  stall penalty never fired: a loophole.
- Gait and body height normal: no knee-walking.

## Run 5: Stage 2b round 3, fixes a–e (2026-12-12, 10:08–12:59 IST)

- **Changes:**
  - (a) `no_progress` penalty (−2/s after 2 s without getting 25 cm closer to the
    waypoint) replaces `stall`, plus a `stuck` ending after 8 s;
  - (b) `feet_stumble` trip penalty (−1 per foot hitting a side);
  - (c) foot-lift targets 10 → 14 cm;
  - (d) time penalty −0.5 → −0.25, progress paid up to 1.0 m/s;
  - (e) 16 rubble variants per level.
- **Run:** `logs/rsl_rl/rescue_go1_rubble/2026-12-12_04-38-33_stage2b_round3`,
  continued from Run 4's `model_6547`, iterations 6547 -> 12546 (6,000), 2 h
  51 min, 13.5–16.4k steps/s, 13 GB.
- **Training:** mean level 2.97 by iteration ~7,000, then flat (level 3 ~47%,
  level 4 ~28% of dogs). Stuck endings fell 18% -> 12%; falls 61% -> 66% became
  the main failure. Thigh penalty stayed tiny (no knee-walking).
- **Evaluation** (3 dogs per tile, 90 s), reached survivor:

  | Level | Run 4, unseen (avg of 3) | **Run 5, seen** | **Run 5, unseen (2027 / 3141 / 5555)** | Run 5 with noise (2027) |
  |---|---|---|---|---|
  | 0 | 100% | 100% | 100 / 100 / 100% | 100% |
  | 1 | 100% | 100% | 100 / 100 / 100% | 100% |
  | 2 | 83% | 93% | 82 / 92 / 93% | 80% |
  | 3 | 47% | 61% | 53 / 64 / 64% | 48% |
  | 4 | 13% | 25% | **21 / 19 / 23%** | 14% |

- **Freeze fixed:** no "out of time" rounds left (stuck dogs now end as
  failures within 8 s), and no-noise is now *better* than with noise (before,
  no-noise was hurt by freezing).
- **Generalisation gap closed:** unseen 60% vs seen 61% on level 3 (Run 4:
  47% vs 58%), so 16 variants did their job.
- **Still fast:** median route speed 1.4–1.7 m/s despite progress being paid only
  up to 1.0 m/s. Arrival and waypoint bonuses plus discounting still reward
  arriving sooner. A cap alone doesn't slow the dog; it needs an explicit cost.
- **Level 4 is still mostly falls** (~79%).
