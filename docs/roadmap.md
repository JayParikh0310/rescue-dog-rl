# Roadmap

Agreed with Jay on 2026-12-11. Stage numbers come from the original plan
(CLAUDE.md section 6); this file is the current, more detailed version.
Every sub-step ends with a run, a log entry (`docs/log.md`), a video where it
makes sense, and a report.

## Order

**1 ✅ → 2a → 2b → 2c → 3 → 6 → 4**, with Stage 5's experiments slotted in
whenever the GPU is free. Stage 7 is a stretch goal.

Stage 4 (final showcase) comes last on purpose: it uses the final, fully
trained brain.

## One brain, passed along (relay)

The brain's inputs are fixed in Stage 2a. From then on each stage continues
training the previous stage's brain instead of starting over:

```
2a (fresh brain) -> 2b continues it -> 2c continues it -> 3 continues it -> final brain
                                                                             |
                                     6 (drone) and 4 (showcase) use the final brain
```

Risk: it may "forget" old skills or adapt slowly. Fix: keep all levels in the
curriculum rotation and let it explore a bit more at the start of each stage.
Exception: Stage 7 (multi-dog) adds inputs, so its brain is partly copied
over rather than continued. "Continue vs fresh" for Stage 3 is a possible
Stage 5 experiment.

## Stages

| Stage | Goal | Done when… | Video | Rough time |
|---|---|---|---|---|
| **1 ✅** | A→B on easy ground | most dogs reach B (test run: 91%) | course video ✅ | done |
| **2a** | Follow waypoint routes, turning between waypoints without stopping | most dogs finish a 3–5 waypoint route on flat ground | quick test video | ~15 min training |
| **2b** | Rubble levels 0–4 + automatic curriculum | most dogs reach level 4 and finish routes there | level videos (side camera), level-distribution figure | 1–2 h training |
| **2c** | Add levels 5–8: gaps, tall ledges, overhangs (crawling), pits/drops (small detours). Continues training the 2b brain | dogs reach level 8; at the pit level they go around instead of falling in | "falls off, one finds the way, then all" level video | overnight |
| **3** | Realism: slippery/dusty surfaces, payload, weaker motors, pushes, **loose rubble** (level 9) | success stays high with all of it on | level 9 video | overnight |
| **5** | Algorithm comparison (PPO vs FastTD3/SAC on easy tasks) and ablations: curriculum on/off, blind vs height scan, with/without privileged critic, transfer from Stage 1 vs scratch | plots and a table for the report | – | 15–60 min per run, in between other stages |
| **6** | **Drone:** height map of a large arena, finds survivors, plans routes with A* around large drops, gives each dog its waypoints; dogs return along their breadcrumbs | dogs reach their survivors along drone paths | **route video** (top-down, coloured dogs and waypoints) | 1–2 days coding, no new training |
| **4** | Final showcase: cleaned-up video set, one dog at levels 0/3/6/9 side by side, optional Blender photoreal render | everything ready for the presentation | all of them | depends |
| **7** (stretch) | Multi-dog: 2–4 dogs per world, collisions, they see each other, crash penalty | dogs avoid each other | arena video with real interaction | several days, only if time allows |

## Stage 2 details (decisions approved 2026-12-11)

- 16 x 16 m tiles with winding routes of 2–5 waypoints; rubble covers the
  whole tile, not just a strip.
- Forward-extended height scan (~3 m) so the dog sees edges and the way
  around; **upward rays included already**, so the brain's inputs stay the
  same from Stage 2 on and later stages continue training it.
- Stage 2 trains from scratch (transfer from Stage 1 is a Stage 5 ablation).
- No speed limit yet; watch whether sprinting hurts on rubble.
- Sub-steps: 2a waypoints on easy terrain → 2b rubble generator, with a
  gallery image of all levels for Jay to approve before training → levels
  0–4 run → 2c levels 5–8 continuing the same brain.
- Curriculum: promote when the route is finished, demote when less than half
  of it is covered; log the level distribution over time.

## Things to keep in mind

- **Report highlights:** curriculum figure (levels rising over time), the
  pit/drop detour video, and Stage 5's comparisons.
- **Overnight runs** (2c onwards): Windows sleep off, charger plugged in;
  check the GPU power cap (25 W vs 110 W) first, it can double training time.
- **Drone honesty:** the drone's "scan" reads the simulator's height map
  (a perfect map); add noise to make it realistic and say so in the report.

## Stage 2b plan (agreed 2026-12-11)

- **Task:** `RescueDog-Route-Rubble-Go1`. Same inputs as 2a; training
  continues the 2a brain (`model_549`).
- **Terrain (rubble v2, after Jay's review: "rubble is a pile, never flat"):**
  16 x 16 m tiles, rows = levels 0–4, 8 random variants. Two layers: a
  heightfield (debris piles, a rough floor of small chunks everywhere, blocks
  and broken slabs lying on the pile) plus real 3D pieces from level 2 up
  (rusty pipes, concrete columns, leaning slabs with a gap underneath, beams,
  irregular lumps). Grey concrete colours.
  | Level | Piles | Floor chunks | Biggest single step (cap) | 3D pieces/tile |
  |---|---|---|---|---|
  | 0 cleared path | gentle swells ~0.2 m | 1.5–4 cm | 6 cm | 0 |
  | 1 | low mounds 0.1–0.3 m | 2–5 cm | 10 cm | 0 |
  | 2 | mounds 0.3–0.7 m | 3–8 cm | 14 cm | ~8 |
  | 3 | piles 0.5–1.0 m | 3–9 cm | 18 cm | ~14 |
  | 4 | piles 0.7–1.4 m | 4–10 cm | 22 cm | ~19 |
  Difficulty comes from step size, slope (piles < ~30°) and clutter, not
  from absolute height; 30–40 cm ledges are saved for level 6 (2c).
  The dog spawns on a small level spot on top of the pile.
- **Mixed tiles (Jay's idea):** a level-N tile is about 50% level-N patches,
  about 20% level N-1 and about 30% easier patches (2 x 2 m patches), so the
  hard level is abundant but transitions and old skills keep being practised.
  The level label is always the hardest obstacle on the tile. The 4 x 4 m
  spawn area is flat.
- **Curriculum:** start on levels 0–1; promote when the whole route is finished,
  demote when less than half of it was covered. Past level 4 a dog goes to a
  random level. Level shares are logged (`Curriculum/terrain_levels/share_level_N`).
- **End the round 3 s after reaching the survivor** (counted as a time-out, not a failure).
- **Fixes from the 2a diagnosis** (dogs froze with the waypoint straight
  behind; action noise never settled):
  1. PPO entropy bonus 0.01 → 0.005.
  2. `stall` penalty (−1 per second) for standing still before the final
     waypoint (turning on the spot doesn't count as standing).
  3. Sharper turns between waypoints: up to 150° (was 100°).
  4. Evaluate both with no noise and with training noise from now on.
- **Checked before training (Jay's request):** `scripts/rubble_gallery.py`
  → `videos/rubble_check/` (gallery, close-ups, stats, 2a-brain walk test).

