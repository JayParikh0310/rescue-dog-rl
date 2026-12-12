# Design draft: skill curriculum restart (Stage 2b v2)

Status: **approved by Jay 2026-12-12 (all 5 decisions in §11 OK); code
written and checked on the GPU (gallery, hard starts, phase switch, smoke
test).** First run: the *continue* variant (below), started 2026-12-12 15:35 IST.

**Continue first, fresh-with-memory second (decided 2026-12-12).** Round 3
was still improving and fails mostly by falling, not by looping, so memory is
not the bottleneck. The first run therefore trains the round-3 brain
(`model_12546`) on this syllabus: task `RescueDog-Route-SkillCont-Go1`, same
terrain/phases/rewards/hard starts, but **no memory inputs** (so the brain
fits as is), levels 0–2 at the start, phase 2 from iteration 2500 (or 1000),
5000 iterations, entropy bonus 0.01 for the first 1500 iterations then 0.005
(`runner.py: EntropyScheduleRunner`), logged under `rescue_go1_rubble`. If
level 4 stays flat, the fresh brain with memory (`RescueDog-Route-Skill-Go1`)
is plan B. Both variants also got an explicit **speed cost**: `overspeed`,
−4 × (speed − 0.8 m/s)², because the progress cap alone did not slow the dog.

Implementation: task `RescueDog-Route-Skill-Go1`
(`src/rescue_dog/tasks/route/env_cfg.py`: `skill_route_terrain_cfg`,
`rescue_go1_skill_route_env_cfg`; terrain skills in `terrains/rubble.py`
`SKILLS`; phase switch `mdp/curriculums.py: skill_phase`; hard starts
`mdp/route_command.py: _hard_start`; PPO `rl_cfg.py`, experiment
`rescue_go1_skill`). Checks: `scripts/rubble_gallery.py --skills`,
`scripts/eval_levels.py --task skill`.

Terrain statistics of the implemented skills (4 tiles each, CPU check):

| Skill | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| rough: pile / biggest step / 98% slope | 0.16 m / 6 cm / 6° | 0.21 / 7 / 7° | 0.30 / 11 / 11° | 0.31 / 12 / 12° | 0.36 / 13 / 14° |
| slopes | 0.15 / 4 / 6° | 0.18 / 4 / 7° | 0.52 / 5 / 16° | 0.89 / 7 / 25° | 1.24 / 9 / 34° |
| steps | 0.15 / 5 / 6° | 0.19 / 11 / 8° | 0.32 / 16 / 12° | 0.36 / 20 / 16° | 0.43 / 25 / 18° |
| objects (pieces per tile) | 1 | 4 | 7 | 10 | 13 (before raising the rate; now ~20) |
| mixed (unchanged, verified identical) | 0.16 / 6 / 6° | 0.22 / 10 / 8° | 0.58 / 15 / 18° | 0.97 / 20 / 27° | 1.27 / 23 / 36° |

Slopes level 4 reaches ~34° (98th percentile), matching mixed level 4 (36°)
rather than the 25° first planned, so the skill column covers what the final
exam needs.

## 1. Goal

**Decent, careful crossings of level-4 rubble** (it's the level that looks like
real rubble and carries the presentation). Slow is fine.

- Target: level-4 mixed rubble **≥ 40% route success** on unseen layouts, no
  noise, plus high per-obstacle reliability; level 3 ≥ 75%; levels 0–2 ≥ 95%.
  Targets, not promises: level 4 is close to the Go1's physical limit.
- Parked: Stage 2c (gaps, crawling) and Stage 3 loose rubble. Kept: the drone
  (Stage 6, no RL training needed) and Stage 5 comparisons.

## 2. Why restart instead of continuing

What Runs 3–4 and round 3 taught us (see `docs/log.md`):

1. Every tile mixes every hazard, so when a dog falls the brain can't tell
   which skill failed, and neither can we.
2. Only ~25–30% of the dogs practise level 4 at any time.
3. Deterministic freezing and "dancing" (fixed with the no-progress penalty)
   and loops like the hooked leg: a brain without memory repeats itself.
4. Style rewards inherited from flat-ground walking (`pose`) may fight the
   large leg motions climbing needs.

A fresh brain costs ~6–8 h of compute in total; the old brain stays as the
"before" for the report (same algorithm, same final exam, so a fair comparison).

## 3. Terrain: columns = skills, rows = difficulty

Same 16 x 16 m tiles, 5 rows (levels 0–4) x 16 columns. Built with the existing
rubble builder by switching its parts on and off, so everything looks alike.

| Columns | Skill | Builder parts | Level 0 → level 4 *(tune)* |
|---|---|---|---|
| 3 | **Rough ground** | debris floor + low mounds | grit 1–4 cm → dense chunks up to 10 cm |
| 3 | **Slopes / piles up and down** | mounds only (+ fine grit), no blocks, no objects | pile height 0.2 → 1.5 m (side slopes ~5° → ~25°) |
| 3 | **Steps and ledges up and down** | draped blocks on gentle ground | single steps 5 → 25 cm |
| 3 | **3D objects** | pipes, columns, beams, leaning slabs, chunks on level-1 ground | 2 small → 20 large pieces per tile |
| 4 | **Mixed rubble (final exam)** | the current generator, unchanged | today's levels 0–4 |

- Mixed columns use the *unchanged* generator, so "mixed level 4" means exactly
  what it meant for the old brain: a fair before/after.
- Routes as now (2–5 waypoints, turns up to 150°).
- **Layout variety:** every tile is a different random layout, and every column
  type has 3–4 independent layouts per level. 80 tiles in total, all trained in
  parallel (see §8 on why staging the variety itself isn't needed).

## 4. Curriculum: two phases, all skills in parallel

Each dog is assigned a column (skill) and climbs its levels with the
existing automatic rule: promote when the whole route is finished, demote
when under half was covered. Past level 4 it goes to a random level of the
same column.

| Phase | When *(tune)* | Share of dogs per column type |
|---|---|---|
| **1. Learn the skills** | iterations 0 → ~4,000, or until the skill columns average level ≥ 3 | rough 20%, slopes 20%, steps 20%, objects 20%, mixed 20% |
| **2. Put it together** | the rest of the run | mixed 55% (biased to levels 3–4), each skill column ~11% (rehearsal, so no skill is forgotten) |

Phase 2 is Jay's "long combined session"; keeping ~45% on the skill columns is
the rehearsal that prevents forgetting. Switching phases = reassigning dogs'
columns from a small curriculum term at the chosen iteration (mjlab's
`proportion` field sets the phase-1 split).

## 5. The brain

- **Fresh, with a short memory:** the actor gets its last **6 steps** of body
  readings (angular velocity, tilt, joint positions/velocities, last action)
  via mjlab's built-in `history_length`, plus the current height scan and
  waypoints. ~0.12 s of memory: enough to notice "I've been pushing and not
  moving". *(Alternative: a GRU, which mjlab's rsl_rl config supports
  (`rnn_type`). Slower to train with PPO; kept as a Stage 5 experiment.)*
- Critic: same privileged inputs as now (true velocity, contacts, ceiling
  rays).
- Network 512-256-128 (actor and critic) *(tune)*. Algorithm: PPO as before.

## 6. Rewards and terminations

Start from round 3's set, with these changes:

| Change | Why |
|---|---|
| Progress paid only up to **0.6 m/s** (was 1.0) | slow and careful by design |
| Time penalty **−0.1** (was −0.25); route time limits scaled for 0.4 m/s | no rush |
| `pose` weight **0.5 → 0.2** *(tune)* | stops punishing the big leg motions climbing needs |
| Keep: no-progress penalty + stuck ending, trip penalty, 14 cm foot lift, thigh-contact penalty, fall and trunk-contact endings | they worked or are neutral |
| **Hard starts:** 25% of rounds start at a random spot *along the route*, on the ground and clear of 3D pieces, instead of on the spawn platform | rare situations (dog right in front of a column or ledge) get practised far more often |

## 7. Checks, training and evaluation

1. **Gallery image** of every skill column x level (like `rubble_gallery.py`)
   for Jay to approve, plus a 2a-style walk test.
2. Smoke test (speed, VRAM, rewards active), ~5 min.
3. **One long overnight run** from scratch, phases 1 and 2: ~8,000–10,000
   iterations, **~5–8 h** *(estimate after the smoke test)*.
4. **Evaluation per skill x level** (extend `eval_levels.py` with the column
   type): tells exactly which skill is weak. Plus mixed levels 0–4 on the same
   unseen seeds (2027 / 3141 / 5555) as the old brain, no noise and with
   noise.
5. Diagnostic video, then the showcase video once level 4 looks good.

## 8. Why not stage the layout variety? (Jay's question)

All 1,024 dogs feed **one shared brain**: every PPO update mixes the
experience of every dog. Putting dog A on layouts 1–8 and dog B on 9–16 means
the brain still sees all 16 in every update, so a "promote to 16" step would
change nothing for the brain. Variety itself isn't hard to learn; difficulty
is. So the curriculum goes over **difficulty and skill**, and variety is maxed
from the start (it's what prevents overfitting). Staging *does* make sense
for things that make the task harder as they widen, e.g. friction/payload
randomisation (that's "automatic domain randomisation"), which fits a later
realism stage.

## 9. Report value

- Before/after: mixed curriculum, no memory (old) vs skill curriculum +
  memory (new), same PPO, same final exam.
- A per-skill table (which skill limits level 4).
- Lessons-learned story: freezing, dancing, trips, how they were found.
- Stage 5 ablations this enables: memory on/off, skill columns vs mixed only,
  with/without hard starts.

## 10. Risks

- Level 4 may stay limited by the Go1's size (25 cm steps vs 30 cm body).
- Hard starts can put a dog somewhere awkward; spawn only on gentle, piece-free
  ground.
- Phase 2 can still erode skills; per-skill evaluation will show it.
- Memory makes the actor's input ~3x bigger: slightly slower, check VRAM.

## 11. Decisions for Jay

1. Targets in §1 OK?
2. Phase-2 split (55% mixed / 45% skills)?
3. Pose weight 0.5 → 0.2, and hard starts at 25%?
4. Memory: 6-step history (recommended) or GRU?
5. OK to spend one overnight run (~5–8 h) on it?
