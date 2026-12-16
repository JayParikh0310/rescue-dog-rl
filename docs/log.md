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

## Run 6: skill curriculum, continuing the round-3 brain (2026-12-12, from 15:35 IST)

- **Why:** round 3 plateaued at mean level ~3 with level 4 failing mostly by
  falls. Instead of restarting, train the same brain on the new skill syllabus
  (docs/design_skill_curriculum.md) to see if focused practice breaks the
  plateau. Fresh brain with memory stays plan B.
- **Task:** `RescueDog-Route-SkillCont-Go1`: 16 columns (rough ×3, slopes ×3,
  steps ×3, objects ×3, mixed ×4) × levels 0–4; phase 1 = 20% of dogs per skill,
  phase 2 (iteration 2500, or 1000 if single-skill dogs average level 3) =
  55% mixed + 11% per single skill; dogs start on levels 0–2; 25% hard starts
  (spawn mid-route on flat, piece-free ground); progress paid up to 0.6 m/s,
  time penalty −0.1, route time limits for 0.4 m/s, pose weight 0.2, **new
  `overspeed` cost −4 × (speed − 0.8)²**; entropy 0.01 for 1500 iterations,
  then 0.005. Actor inputs unchanged (no memory).
- **Checks before the run (GPU):**
  - skill gallery `videos/skill_gallery/` (stats in `terrain_stats.txt`):
    level-4 pile / biggest step: rough 0.51 m / 13 cm, slopes 1.39 m / 9 cm,
    steps 0.56 m / 24 cm, objects 20 pieces, mixed 1.57 m / 26 cm;
  - `scripts/check_skill_task.py` (512 dogs, round-3 brain, 40 iterations):
    22% hard starts, 0 of 150 hard-started dogs fell in their first second
    (normal starts 0 of 526); phase switch counted from the run start despite
    the restored step counter (switched at 20 for 15 requested: no dog had
    reset yet in the first few iterations), shares after switch close to
    target (mixed 50%, others 10–15%);
  - 10-iteration smoke test with the real command: checkpoint loads,
    iterations continue at 12547, ~1.3 s/iteration.
- **Fix found while testing:** resuming restores mjlab's step counter
  (~12546 iterations), which would have triggered phase 2 at once; the phase
  clock now ignores such jumps and logs `Curriculum/skill_phase/run_iteration`.
- **Run:** `logs/rsl_rl/rescue_go1_rubble/<date>_skill_cont`, script
  `logs/skill_cont.sh` (then evaluation into `docs/results/skill_eval.csv` and
  `docs/results/stage2b_eval.csv`, log `logs/eval_skill_cont.log`).
- **Run:** `logs/rsl_rl/rescue_go1_rubble/2026-12-12_10-05-33_skill_cont`,
  iterations 12546 -> 17545 (5,000), 15:35–17:43 IST (2 h 8 min), 11 GB.
  Phase 2 started at run iteration 2500 (single skills averaged ~2.8 < 3, so
  no early switch).
- **Training curves:** mean level flat at 2.8–2.9 the whole run (level 4 ~30%
  of dogs); speed cost dropped from −0.30 to −0.03 within ~500 iterations (the
  dog slowed down at once); after phase 2, `stuck` endings rose (0.05 -> 0.13
  per log step) and arrivals fell (1.30 -> 1.13): mixed rubble is harder.
  **Note:** the mean level cannot go much above ~3 even for a perfect dog,
  because a dog that finishes level 4 is sent to a random level 0–3 (mjlab's
  rule). The round-3 "plateau at 2.97" was partly this ceiling; the
  evaluation, not the level curve, is the real measure.
- **Evaluation, reached survivor (3 dogs per tile, 90 s, no noise):**

  | Skill | Seen L2 / L3 / L4 | Unseen (2027) L2 / L3 / L4 | With noise (2027) L4 |
  |---|---|---|---|
  | rough | 100 / 100 / 95% | 100 / 98 / 97% | 92% |
  | slopes | 91 / 75 / 26% | 79 / 72 / **40%** | 21% |
  | steps | 97 / 95 / 81% | 100 / 86 / 83% | 73% |
  | objects | 100 / 92 / 82% | 100 / 82 / 81% | 90% |
  | mixed | 88 / 48 / 20% | 68 / 40 / **14%** | 10% |

  Same exam as round 3 (`--task rubble`, 16 mixed variants, unseen):

  | Level | Round 3 (2027 / 3141) | **Run 6 (2027 / 3141)** |
  |---|---|---|
  | 2 | 82 / 92% | 82 / 80% |
  | 3 | 53 / 64% | 41 / 49% |
  | 4 | 21 / 19% | **6 / 10%** |

- **Verdict:** single skills are now strong (steps, objects and rough
  80–97% at level 4), and the dog walks at ~1.0 m/s instead of 1.4–1.7.
  But on mixed rubble, the exam that matters, it got **worse** (level 4
  21% -> 6–10%, level 3 ~58% -> ~45%). Slopes (big 30°+ mounds) is the weak
  skill (40%), and mixed level 4 is full of those mounds. Suspects: the
  slow-walking settings (progress cap 0.6 m/s + speed cost) take away the
  momentum used to climb steep mounds; less mixed practice in phase 1 (20%)
  let mixed-specific skill fade. Not yet checked: *where* the falls happen
  (uphill / downhill / on pieces). `model_12546` (round 3) stays the best
  brain on mixed rubble.


### Run 6 diagnosis (2026-12-12 evening)

- **When did mixed rubble get worse?** Same exam (unseen mixed, seed 2027,
  no noise), reached survivor at levels 2 / 3 / 4:

  | Checkpoint | Phase | L2 | L3 | L4 |
  |---|---|---|---|---|
  | 12546 (round 3, start) | – | 82% | 53% | 21% |
  | 13050 (+500 iterations) | 1 | 76% | 36% | 9% |
  | 14050 | 1 | 65% | 27% | 6% |
  | 15050 (end of phase 1) | 1 | 64% | 30% | 5% |
  | 16050 | 2 | 75% | 34% | 6% |
  | 17545 (final) | 2 | 82% | 41% | 6% |

  Most of the drop came in the first 500 iterations, when the dog slowed
  down (speed cost −0.30 -> −0.03), so the slow-walking reward changes are
  the main cause. Phase 1's small mixed share made it slide further; phase 2
  won back levels 2–3 but not level 4.
- **Fall analysis** (`scripts/fall_analysis.py`, 64 dogs per level, 90 s,
  log `logs/fall_analysis.log`):
  - Failures don't come from speed: the speed 0.3 s before a failure was
    *below* the normal walking speed (round 3: 0.69 vs 1.00 m/s median;
    Run 6: 0.58 vs 0.64).
  - Level 4 failure rates per minute spent in each situation, round 3:
    flat/gentle 3.5, downhill >12° 6.4, uphill >12° 8.9, next to a piece
    (<0.3 m) 7.7, uphill next to a piece 12.1. Run 6 is similar. Most
    failures still happen on "flat" ground (39–44%), because that's where the
    dogs spend most of their time. Small block edges don't show up in this
    slope measure.
  - Level 4 failure reasons, round 3 / Run 6: fell 225 / 224, body hit 130 /
    66, stuck 113 / 107, left route 18 / 17. Stuck is ~25% of failures for
    both.
  - Success computed from these rounds: L3 55% -> 37%, L4 17% -> 10%.
- **Diagnostic video** `videos/diagnostic/skill_cont_slopes4_mixed34.mp4`
  (slopes L4, mixed L3, mixed L4; 3 dogs each; 75 s; 68 min render while
  sharing the GPU). Tally: slopes L4 reached 3 / fell 6 / stuck 4; mixed L3
  8 / stuck 3 / body 1 / left route 1; mixed L4 1 / fell 11 / stuck 1 / body 2.

### Downhill check (2026-12-12, Jay's video reading vs data)

`scripts/fall_analysis.py` extended (speed and failures by slope, crests,
route covered; `logs/fall_analysis_downhill.log`). Level 4:
- Run 6 really is slower downhill (>20°: 0.63 vs 1.23 m/s) and climbs much
  better (12–20° up: 0.58 m/s and 7.7 failures/min vs 0.21 m/s and 10.3).
- But on steep descents it fails just as often per minute (9.7 vs 9.0), so
  **per metre twice as often** (0.26 vs 0.12): slowing down doesn't make
  descents safer; handling them does.
- Per metre, Run 6 is worse on flat ground (0.11 vs 0.07) and downhill,
  much better uphill (0.22 vs 0.82). Slower = more minutes per route = more
  chances to fail, which is why it scores lower overall.
- Run 6 fails *earlier* on the route at level 4 (median 25% covered vs 30%).
- Failures at crests: 8–13%, not much riskier than flat ground.

## Run 7: finer ladder + descent practice, continuing round 3 (2026-12-12, from 23:35 IST)

- **Why:** Run 6 diagnosis + Jay's video reading: descents and block edges
  are where the dog fails; the global 0.8 m/s limit hurt; the uphill gain
  came with slope practice (keep it).
- **Task:** `RescueDog-Route-Ladder-Go1`, from `model_12546`, 8000 iterations,
  save every 10, entropy 0.005 (no schedule).
  - Terrain: 7 rows = levels 0, 1, 2, 2.5, 3, 3.5, 4 (in-between levels =
    the higher level's tile with fewer of its hardest patches:
    2.5 = level-3 tile with 15% level-3 patches, 3.5 = level-4 tile with
    25%; `RubbleTerrainCfg.row_plan`). CPU stats, mixed, share of ground
    steeper than 20°: L2 18%, L2.5 23%, L3 27%, L3.5 33%, L4 42%.
  - Columns: mixed ×10 (65% of dogs), slopes ×4 (25%), steps, objects (5%
    each). Dogs start on rows 0–4.
  - Rewards: round-3 speed settings (progress to 1.0 m/s, time −0.25) plus
    `overspeed` −4×(speed−1.2)²; pose 0.2 and route time for 0.4 m/s (from
    Run 6); new `crash` −10 on falls/body hits (fall = 20 in total);
    no-progress −1.5/s after 3 s (stuck after 8 s = 17.5), so pausing to find
    footing is cheaper than falling.
  - Hard starts: 30% of rounds; 40% of those on a mound top facing down,
    20% at a mound foot facing up, 40% anywhere (now allowed 0.25 m from
    pieces).
- **Checks:** in-between level stats (above); hard-start check with the
  round-3 brain: 28% hard starts, 0 of 196 fell in the first second
  (16 descent, 15 climb starts while dogs were on low rows; the first
  version found no descent spots because it wanted a flat footprint *and*
  a 20 cm drop within 1 m, fixed by looking 1.2 m ahead, a 15 cm drop and
  a 12 cm footprint range for slope starts); 10-iteration smoke test,
  1.43 s/iteration.
- **Training:** 23:35 → 03:14 IST (3 h 39 min, ~1.6 s/iteration). Row mean
  rose to 4.3 (of 6) by iteration 15000 and then held (4.34 at the end;
  27% on L3, 30% on L3.5, 20% on L4). Overspeed −0.02 and crash −0.05 per
  episode: small, so they shape behaviour rather than dominate.
- **Results (best brain so far):** `run7_ladder/model_20545.pt`.
  Exam on the round-3 tiles (3 dogs per tile, 90 s), reached survivor:

  | terrain | L2 | L3 | L4 | round 3 L2 / L3 / L4 |
  |---|---|---|---|---|
  | unseen 2027 | 92% | 64% | 28% | 82 / 53 / 21% |
  | unseen 3141 | 94% | 77% | 31% | 92 / 64 / 19% |
  | unseen 5555 | 97% | 75% | 37% | 93 / 64 / 23% |
  | seen 7270 | 95% | 68% | 40% | n/a |
  | 2027 + action noise (stochastic) | 88% | 57% | 29% | L4 14% |

  Per skill at L4 (unseen 2027): rough 100%, steps 90%, objects 95%,
  slopes 51% (Run 6: 40%, so the uphill skill was kept and improved),
  mixed 35%.
  Mid-run exam (2027) L2/L3/L4: 13550 85/58/15, 14550 84/53/18,
  16550 89/66/32, 18550 90/65/27, 20545 92/64/28: a dip in the first
  ~2000 iterations, then a rise, flat after ~16500.
- **Fall analysis (L4, unseen 2027, 4 dogs × 16 tiles):** reached 29%
  (round 3 17%, Run 6 10% on the same tiles). Walking speed median 0.98,
  90th pct 1.40 m/s (round 3: 1.68). Failures per 100 m: downhill >20°
  10.6 (round 3 ~12, Run 6 ~26), uphill 12–20° 28 (round 3 ~82, Run 6
  ~22), flat 4.0 (round 3 ~7, Run 6 ~11). Uphill failures happen at
  ~0.05 m/s: the dog stalls and gets stuck rather than falling. Stuck
  endings: 104 of 339 failures (31%); what was ahead: piece 43, step/wall
  44, open ground 15. Median route covered before failing: 35%.
  **Correction (next day):** the "step/wall ahead" label counted any 15 cm
  rise within 0.65 m, which includes plain slopes of ~13°+, so the claim
  "mostly real blocks" was wrong; see the stuck check below.
- **Video:** `videos/diagnostic/run7_slopes4_mixed34.mp4` (same tiles as
  Run 6's). Rounds ended: slopes L4 reached 9 / fell 2 / stuck 4 / left
  route 1; mixed L3 reached 12 / stuck 2; mixed L4 reached 4 / fell 5 /
  stuck 6 / body hit 1. Jay: stuck dogs stop on ground that looks
  crossable (e.g. a plain slope).
- **Stuck check** (`fall_analysis.py` with a new stuck classifier: walks
  the ground towards the waypoint cell by cell, separates sudden steps
  from smooth slopes; `logs/fall_analysis_run7_stuck.log`). L4, 100 stuck
  endings: piece 39, step 28 (median 12 cm, max 20 cm, none >= 22 cm),
  smooth slope 21 (median 17°), open ground 12; 75-92% standing still.
  The same brain crosses the steps-only L4 tile 90% of the time, so these
  are **hesitations, not physical limits**. With action noise: stuck
  100 -> 75 and stuck dogs wiggle instead of standing (16-24% still), but
  falls + body hits 190 -> 268 and reached 152 -> 115: the freeze is a
  learned "don't know what to do" response, not an exam artefact.
  Bug found: the 4 terrain border boxes (100 m long) were in the "rubble
  piece" list (route_command `_build_ground`), inflating "blocked by piece"
  in the analysis and blocking hard starts on the ~4 tiles nearest them;
  fixed (pieces with bounding radius >= 3 m skipped).

## Run 8: memory + stuck timer + longer outlook, continuing Run 7 (2026-12-15, from ~01:45 IST)

- **Why:** the stuck check (above). Two causes reinforce each other:
  (1) no memory: a dog that has stopped sees nearly the same picture every
  step and keeps choosing "stand"; it also cannot work out its own speed
  (true speed is critic-only), which makes downhill speed control and
  noticing trips hard; (2) gamma 0.99 at 50 decisions/s = ~2 s outlook: a
  fall now costs 20, while freezing costs ~1.5/s of which only ~2 s
  "counts", so freezing looks ~7x cheaper than a risky step.
- **Task:** `RescueDog-Route-Memory-Go1` = Run 7's ladder setup plus:
  - actor sees the last 6 body readings (0.12 s) of angular velocity,
    gravity, joint positions/velocities and actions; actor and critic get
    `stuck_time` (seconds without progress / 8, capped at 1);
  - `overspeed_crest`: speed limit 0.8 m/s on descents >12° or at a crest
    (ground 0.3-1.0 m ahead drops >12°), 1.2 m/s elsewhere (tests Jay's
    "too fast downhill" idea directly);
  - gamma 0.995 (~4 s outlook); checkpoints every 50 iterations.
- **Warm start by network surgery** (`runner.SurgeryRunner`): Run 7's
  weights are copied to the matching inputs (history terms: newest frame),
  new input columns start at weight 0, normaliser stats copied per frame,
  optimizer restarted. `scripts/check_surgery.py`: largest action
  difference to Run 7 over 100 steps x 64 dogs = 1.9e-6 (PASS). Actor
  593 -> 804 inputs, critic 620 -> 621. First 100 updates: critic only
  (actor parameters put back after each update) so the critic adapts to
  the new gamma before it steers the actor.
- **Smoke test:** 10 iterations, 1.95 s/iteration (Run 7 1.57 s: history
  buffers), value loss 1.8 -> 0.6. Eval scripts got `--memory` and were
  tested on a Run 8 checkpoint.
- **Run:** 7000 iterations (20545 -> 27544), ~3.8 h, then exams, per-skill
  check, fall analysis (deterministic + stochastic) and mid-run exams
  (`logs/run8_memory.sh`, status in `logs/run8_status.log`).
- **Training:** 01:40 -> 04:54 IST (3 h 13 min, ~1.67 s/iteration). Critic
  warm-up ended cleanly after 100 updates. Row mean 4.36 at the end (Run 7
  4.34); 23% on L3, 33% on L3.5, 21% on L4.
- **Results:** `run8_memory/model_27544.pt`. Exam (3 dogs/tile, 90 s),
  reached survivor, Run 8 vs Run 7:

  | terrain | L2 | L3 | L4 | Run 7 L2 / L3 / L4 |
  |---|---|---|---|---|
  | unseen 2027 | 91% | 74% | 28% | 92 / 64 / 28% |
  | unseen 3141 | 96% | 76% | 39% | 94 / 77 / 31% |
  | unseen 5555 | 97% | 77% | 36% | 97 / 75 / 37% |
  | seen 7270 | 96% | 77% | 45% | 95 / 68 / 40% |
  | 2027 + action noise | 88% | 75% | 29% | 88 / 57 / 29% |

  Unseen average: L3 76% (Run 7 72%), L4 34% (Run 7 32%). Per skill at L4:
  rough 96, slopes 62 (Run 7 51), steps 84 (90), objects 86 (95), mixed 38
  (35). Mid-run L4 (2027): 21550 26%, 22550 28%, 24550 30%, 26550 32%,
  27544 28%: flat.
- **Fall analysis L4 (deterministic), Run 8 vs Run 7:** reached 34% vs 34%;
  stuck 71 vs 100; fell 102 vs 115; **body hit 99 vs 75**; downhill >5°
  5.1 vs 8.5 failures per 100 m (down >20°: 7.5 vs ~11); flat 3.8 vs 3.8;
  uphill 17.3 vs 17.6; crest failures 52 (19%) vs 30 (9%). Stuck dogs:
  steps still small (median 11 cm, none >= 22 cm), slopes median 23°.
- **Verdict:** the targeted problems improved (stuck -29%, downhill
  failures per metre -40%, L3 much steadier under action noise 57 -> 75%),
  but level 4 overall only +2 points (inside exam noise): the gains were
  eaten by more body hits and crest failures. By the rule agreed before the
  run (clearly beat ~32%), the walking brain is close to its limit for this
  setup.


### Body-hit diagnosis and GPU-memory check (2026-12-15)

- `fall_analysis.py` gained a body-hit probe (analysis-only contact sensor
  on trunk + head with world position and direction, recorded by wrapping
  the trunk_contact rule at the moment it fires). Log:
  `logs/fall_analysis_bodyhits.log` (Run 8 and Run 7, levels 3-4, unseen 2027).
- **~80% of "body hits" are the head**: the underside of the head sphere
  (6 cm radius, 0.24 m in front of the trunk centre, ahead of the front
  hips) pushed from below, on step edges or 3D pieces about equally. Nose
  pitched down at the moment: median +19-22° (Run 8) vs +16° (Run 7). Run 8
  also carries its trunk lower (median 0.27 m above the ground vs 0.30 m)
  and is slow at the moment (~0.45 m/s). So the problem is **nose-dipping**
  (crouching and pitching forward while braking or stepping down), not belly
  scraping. L4 Run 8: 27 of 100 hits at a crest, 17 downhill, 55 on flat
  ground next to pieces (60% within 0.3 m of a piece).
- **GPU memory:** 1024 dogs already peak at 7.4 GB of 8 GB; 1536 and 2048
  fail at CUDA-graph creation. More dogs per step is not possible on this
  laptop without shrinking the contact buffers.


## Run 9: "keep your head up" (2026-12-15/16, overnight)

**Task** `RescueDog-Route-HeadUp-Go1` (`rescue_go1_headup_route_env_cfg`),
continuing Run 8's `model_27544` (same brain inputs, so a plain load; the
SurgeryRunner still gives the critic 100 warm-up updates for the new
penalties). 6000 iterations, 1024 dogs, gamma 0.995. Pipeline
`logs/run9_headup.sh` (train -> exams -> per-skill -> fall analysis ->
penalty check -> mid exams -> video), status in `logs/run9_status.log`.

**What changed (from the body-hit diagnosis above):** three dense warning
penalties that act *before* a touch, plus more top-level practice:
- `head_clearance` (-2/s at most): gap between the bottom of the head sphere
  and the highest height-scan hit (ground or rubble piece) within 12 cm of a
  point 8 cm ahead of the head. 0 above 10 cm, rising linearly to full at 0.
- `nose_dive` (-1/s at most): nose-down pitch beyond (downhill slope + 10°),
  full at 20° beyond. Leaning into a descent is free; uphill counts as flat.
- `low_body` (-1/s at most): trunk below 0.25 m above the heightfield, full
  at 0.17 m. No reward for standing taller (keeps crawling possible later).
- Curriculum: a dog promoted off level 4 goes to a random row of 3.5-4
  (`graduate_min_row=5`) instead of any row.

**Pre-check** (`scripts/check_headup_terms.py`, Run 8 brain, no training,
levels 3-4 unseen 2027, 128 dogs x 60 s; first settings: margin 8 cm,
height target 0.27 m):
- Normal walking: head gap median 0.23 m (p5 0.09), trunk height median
  0.31 m (p5 0.21), nose-down-beyond-slope median -2° (p95 +13°).
- Active in normal walking: head 3.3%, nose 10.8%, height **25.4%** (too
  often -> target lowered to 0.25 m). Total cost ~0.17/s (progress pays ~3/s).
- 104 body hits: the head warning was on in 84% of the 0.5 s before (78% at
  half strength or more), nose 71%, height 73%, at least one of them 100%.
  But the head warning only came on ~0.06 s before the hit (head gap 0.22 m
  half a second before, 0.01 m at the hit) -> margin widened to 10 cm.
  Nose-down beyond slope: -4° half a second before, +8° at the hit;
  trunk 0.34 m -> 0.26 m. The dive happens fast, in the last half-second.

**Training:** 00:46-03:42 IST 2026-12-16, iterations 27544 -> 33543,
1.55 s/iteration, 6.3 GB GPU. Training level mean ~5.2 (row 3.5+) with
~40% of dogs on level 4 (Run 8: 4.4 and 23%), so mean training reward fell
(+4.7 -> about -3): harder ground, not a worse brain. The new penalties cost
only ~0.03 per round.

**Exam** (`run9_headup/model_33543.pt`, 3 dogs per tile, 90 s; reached survivor):

| Exam | L2 | L3 | L4 | Run 8 L3 / L4 |
|---|---|---|---|---|
| Unseen 2027 | 92% | 83% | **43%** | 74 / 28% |
| Unseen 3141 | 97% | 82% | **52%** | 76 / 39% |
| Unseen 5555 | 98% | 81% | **48%** | 77 / 36% |
| Seen 7270 | 98% | 84% | 48% | 77 / 45% |
| 2027 + action noise | 90% | 74% | 40% | 75 / 29% |

Unseen averages: **L3 82% (Run 8 76%), L4 48% (Run 8 34%)**: the biggest
level-4 gain so far, and seen = unseen (no overfitting). Levels 0-1 100%.
Level-4 median speed 1.01-1.06 m/s (slightly slower).

**Per skill** (unseen 2027, L4; Run 8 in brackets): rough 98 (96), slopes
**76 (62)**, steps 85 (84), objects 92 (86), mixed 36 (38). Odd dip: objects
L3 74% (61 rounds; probably noise, objects L4 is 92%).

**Over training** (unseen 2027, L4): Run 8 final 28% -> 37 (28550), 35
(29550), 37 (30550), 38 (31550), 44 (32550), 43 (33543). Most of the gain
came in the first 1000 iterations; the last step up may partly be exam noise.

**Fall analysis** (`logs/fall_analysis_run9.log`, unseen 2027, 64 dogs per
level, 90 s; Run 8 in brackets):

| Level 4, deterministic | Run 9 | Run 8 |
|---|---|---|
| Reached survivor | **176 of 383 rounds (46%)** | 145 of 423 (34%) |
| Body hits | **64** | 99 |
| Falls | 75 | 102 |
| Stuck | 59 | 71 |
| Crest failures | **21** | 52 |
| Failures per 100 m uphill / downhill / flat | 10.6 / 4.4 / 2.9 | 17.3 / 5.1 / - |
| Body hits: head share, nose pitch at hit | 62%, +10° | 78%, +19° |

- Level 3: failures 72 vs 119 (body hits 19 vs 36, stuck 20 vs 37).
- With action noise, L4: reached 35% vs 28%, body hits 73 vs 110, falls
  109 vs 142.
- Stuck endings are still steps (median 12 cm) and slopes (~19°) that the
  dog can cross; that problem is smaller but not gone.

**Penalty check, final brain vs Run 8** (`logs/headup_check_run9.log`,
levels 3-4, 128 dogs x 60 s): normal-walking head gap p5 0.12 m (Run 8
0.09), trunk p5 0.24 m (0.22), nose-down p95 +11.7° (+13.3°); warnings
active 2.4 / 7.5 / 7.4% of the time (6.2 / 10.9 / 15.7%). Body hits 62 vs
74. The remaining hits still come fast (warning on ~0.06 s before, gap 0.23
m half a second before). Note: the same Run 8 brain gave 104 hits in the
pre-check and 74 here (same tiles); body-hit counts from one 60 s run swing
by about +-30%, so the fall analysis (90 s, more rounds) and the exams are
the numbers to trust.

**Video:** `videos/diagnostic/run9_slopes4_mixed34.mp4` (same tiles as the
Run 7 video). Rounds ended: slopes L4 reached 10 / fell 1 / stuck 1; mixed
L3 reached 9 / stuck 1 / body hit 1; mixed L4 reached 9 / fell 3 / stuck 2
/ body hit 1 (Run 7: 4 / 5 / 6 / 1).

**Verdict:** a real improvement, the biggest since Stage 2b started.
Level 4 34% -> 48% on unseen rubble, body hits down about a third, crest
failures more than halved, and the nose is ~10° higher at the remaining
hits. Not yet separated: how much comes from the head-up penalties vs. the
extra level-4 practice (needs a one-change ablation run). Run folder 1.5 GB.


### Friction sweep, Run 9 brain (2026-12-16)

`eval_levels.py --friction F` fixes every dog's foot friction (normally
random 0.3-1.5 per dog, drawn once at the start of training and kept for
the whole run; the feet have contact priority, so their friction is what
counts). Unseen 2027, 3 dogs per tile, 90 s, reached survivor
(`docs/results/friction_sweep.csv`, `logs/friction_sweep.log`):

| Foot friction | L2 | L3 | L4 | L4 median speed |
|---|---|---|---|---|
| 1.0 (dry concrete) | 95% | 82% | 52% | 1.02 m/s |
| 0.6 | 96% | 79% | 47% | 1.04 |
| 0.45 | 93% | 73% | 31% | 0.98 |
| 0.3 (wet / dusty) | 82% | 54% | 19% | 0.97 |
| 0.2 (very slippery) | 72% | 31% | 8% | 1.00 |
| random 0.3-1.5 (normal exam) | 92% | 83% | 43% | 1.01 |

- Fine down to ~0.6; below that, level 4 drops fast (0.3: 19%).
- The dog barely slows down on slippery ground (L4 median 1.02 -> 0.97 m/s):
  it doesn't adapt its walking to the grip it feels.
- Likely reason (hypothesis, not checked): friction is fixed per dog for
  the whole training run, so low-grip dogs fail more, get demoted, and spend
  their time on easy levels; hard rubble is mostly practised with good grip.


### Run 9 ablation: extra level-4 practice only (2026-12-16)

`RescueDog-Route-PracticeOnly-Go1`: Run 8 + graduates kept on rows 3.5-4,
**no** head-up penalties; same start (Run 8 model_27544), 6000 iterations,
12:43-15:37 IST. Run folder `2026-12-16_07-13-07_ablation_practice_only`.

| Unseen exam (L3 / L4) | Run 8 | Practice only | Run 9 (practice + head-up) |
|---|---|---|---|
| 2027 | 74 / 28% | 75 / 36% | 83 / 43% |
| 3141 | 76 / 39% | 77 / 42% | 82 / 52% |
| 5555 | 77 / 36% | 75 / 40% | 81 / 48% |
| **Average** | **76 / 34%** | **76 / 39%** | **82 / 48%** |

Fall analysis, level 4 (unseen 2027, 64 dogs, 90 s):

| | Run 8 | Practice only | Run 9 |
|---|---|---|---|
| Reached | 34% | 38% | 46% |
| Body hits | 99 | 66 | 64 |
| Head share / nose pitch at hit | 78% / +19° | 82% / +16° | 62% / +10° |
| Stuck | 71 | **95** | 59 |
| Failures per 100 m uphill | 17.3 | 16.4 | **10.6** |
| Crest failures | 52 | 34 | 21 |

- Split of Run 9's +14 points at level 4: about **+5 from the extra
  practice** (it also includes 6000 more iterations of training) and
  **+9 from the head-up penalties**. Level 3's +6 comes entirely from the penalties.
- Practice alone already cut body hits (99 -> 66), but the hits stay
  nose-down head hits. The penalties changed the posture (fewer head hits,
  nose 6° higher) and, unexpectedly, mostly helped **climbing**: uphill
  failures 16.4 -> 10.6 per 100 m and stuck 95 -> 59. Likely reason: with the
  head up, the chin no longer catches step edges and slope tops on the way up.


## Stage 3a: slippery ground (built 2026-12-16, not trained yet)

Design and reasons: `docs/design_stage3.md`. Task
`RescueDog-Route-Slippery-Go1`, continuing Run 9's `model_33543`: grip
redrawn every round plus wet patches (per foot, every step), slippery level
ramped by success, payload 0-2 kg, motor strength +-10%, actor memory
6 -> 15 steps, critic gets true foot grip + payload. Code:
`mdp/slippery.py`, `env_cfg.py` (`apply_stage3_inputs`, `apply_slippery`),
`runner.Stage3Runner` (surgery now also grows history length). Checked so
far without the GPU: configs load; the history surgery on a mock layout
gives the same first-layer output (max difference 8e-5). Still to check on
the GPU (`logs/stage3a_checks.sh`, ~10 min): surgery on the real model,
wet patches reaching the feet, speed and GPU memory. Training pipeline:
`logs/stage3a.sh`.
