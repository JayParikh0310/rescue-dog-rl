# Design decisions

Each decision with its reason, so the report can explain *why*.

## Stage 1: A->B task (2026-12-11)

- **Stay at B instead of ending the episode on arrival.** A real rescue dog's
  job at the survivor is to stay and deliver supplies; arriving earlier earns
  more `stand_at_goal` reward (so speed is rewarded); in videos dogs gather at
  B instead of vanishing.
- **Actor does not get the body's true speed** (only the critic does): a real
  Go1 can't measure it reliably. This is the asymmetric actor-critic.
- **`progress` reward is potential-based** (metres closer to B per second):
  summed over an episode it equals the distance covered, so it can't be farmed
  by walking back and forth. First step after a reset pays 0.
- **Random start heading** so the dog must learn to turn towards B.
- **No curriculum in Stage 1** on purpose: it is the baseline for the
  "with vs without curriculum" ablation.
- **Trained from scratch, not from the flat-walking brain:** the inputs differ
  (walking brain: velocity command, blind; new brain: goal + time + 187-ray
  height scan), so the first layer doesn't fit. A blind walking brain plus a
  steering rule would work on flat ground but could never learn rubble.
  Warm-starting is a possible ablation (see below).

## Stage 2a: routes and the final input layout (2026-12-11)

- **Inputs fixed from here on** (later stages continue training this brain):
  current waypoint, next waypoint, "is final" flag, route time left, forward
  ground scan (3.0 x 1.6 m, ~2.3 m ahead, so edges and drops are visible
  before stepping on them), 18 upward rays (ceiling height, for crawling
  under overhangs in 2c). Upward rays are included now even though 2a has no
  overhangs, so the input size never changes again.
- **Progress reward uses "route left"** (distance to the current waypoint plus
  the rest of the route), so it doesn't jump when the next waypoint appears.
- **Next waypoint appears within 0.5 m** of the current one; the dog only
  stops at the final one.
- **Per-route time limit** (length / 0.6 m/s + 8 s) instead of a fixed 20 s,
  because routes vary from 6 to 30 m.
- **Cost:** the bigger scan makes training ~50% slower per iteration
  (1.5 s vs 1.0 s at 1024 dogs). Acceptable; could use a coarser grid far
  ahead if needed.

## Stage 2b: rubble generator v2 (2026-12-11)

- **Why v2:** v1 (flat ground with flat-topped slabs) didn't look or behave
  like rubble. Real collapse debris is a pile: rough everywhere, mostly small
  pieces, occasional big ones (USAR guides, NIST response-robot test courses).
- **Heightfield + real 3D pieces:** the heightfield is cheap to collide with
  and ray-cast but has no undersides; 3D pieces (boxes, cylinders, convex
  meshes) add pipes a foot can catch on and leaning slabs with gaps. Measured
  cost: 11% simulation speed (18.7k -> 16.6k steps/s at 1024 dogs), no
  contact overflows, same GPU memory.
- **Everything drapes over the pile,** so each level's step cap holds even on slopes.
- **No slippery gravel physics:** simulating loose particles is far too slow.
  Slipping comes from friction randomisation and a few loose pieces (Stage 3).
- **Spawn spot:** a small level area on top of the pile, origin z = its height.
  Tiles are never shifted vertically, so neighbouring tiles meet at the same
  height (seams <= 2 cm).
- **Gate before training:** the Stage 2a brain must reach the survivor on more
  than 50% of routes on levels 0–1 (result: 93% / 73%).

## Overall architecture: drone plans, dog walks (agreed 2026-12-11)

- **Hierarchical navigation.** The drone is the *global planner*: it scans
  the area, builds a height map, finds survivors and plans a route for each
  dog as a list of waypoints (classical planner such as A*, not RL, which
  also keeps the project distinct from classmate project #11, a drone-only
  RL rescue project). The dog is the *local controller*: its RL policy
  crosses whatever is between two waypoints.
- **Detours split by size.** Small detours (a pit, ledge or drop within
  ~2–3 m) are learned by the dog, which needs a forward-extended height scan
  (~3 m x 2 m) to see the edge and the way around. Large detours (e.g. a
  100 m drop) are the drone's job: its waypoints route around them. Drone
  waypoints can be coarse (8–15 m apart) so the dog must still do real local
  navigation between them.
- **Waypoint chains, not single goals.** A small non-learned "waypoint
  manager" gives the dog its next waypoint when it gets within ~0.4 m of the
  current one; the dog's brain only sees the current (and optionally the next)
  waypoint. It stands still only at the last one (the survivor). The return
  trip is the same list reversed (breadcrumbs).
- **One training run for both skills:** every episode is a chain of
  waypoints over the dog's current terrain level; the curriculum promotes
  dogs that complete their route to harder rubble and demotes those that
  fail badly.
- **Dogs pass through each other** for now: in mjlab every dog is its own
  simulated world (that's what makes 1024 dogs train in parallel), so they
  can't sense or touch each other. The drone is responsible for not sending
  dogs through the same spot at the same time. A **multi-dog stage**
  (2–4 dogs per world, collision penalty, dogs sensing each other) is a
  later stretch goal.

## Videos (agreed 2026-12-11)

Two kinds:

1. **Route video** (showcase): top-down fixed camera over a large shared
   arena (~40–50 m), 8–10 dogs in distinct colours, each with its own chain
   of waypoints in the same colour: small, faint intermediate markers, a tall
   beacon at the final one, optionally a faint dotted line linking them (the
   drone's plan) and markers that fade once passed. A coloured ring under each
   dog for visibility; 1920x1080 or 4K. Routes fan out from a shared start
   edge; crossings show as brief overlaps.
2. **Terrain / level videos** (learning story): 16–20 dogs on one course of
   one level, high side camera (course runs left to right, so heights and
   drops are visible), wide ground around the path, same rules as training
   (respawn on fall, brain hot-swapped every checkpoint). For hard levels the
   video starts at the checkpoint where dogs first reach that level (stated in
   the video's description, no cuts inside the video).

Playback details: training-style action noise (less robotic), staggered
respawns (no synchronized waves), more video time where learning happens
(iteration label stays honest).
