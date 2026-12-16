# Stage 3a design: slippery ground, payload, motor strength

Agreed with Jay on 2026-12-16, after the Run 9 friction sweep. Task
`RescueDog-Route-Slippery-Go1` (`rescue_go1_slippery_route_env_cfg`),
continuing Run 9's `model_33543`. Loose rubble is Stage 3b (separate step,
so we can see what each change does).

## Why

The friction sweep showed the Run 9 brain holds up to grip ~0.6 but
collapses below it (level 4: 52% at 1.0, 19% at 0.3, 8% at 0.2), and
it doesn't slow down on slippery ground. Until now each dog's grip
(mjlab default, 0.3-1.5) was drawn **once at the start of training** and
kept forever, so low-grip dogs got demoted and hard rubble was practised
almost only with good grip.

## What changes

| Piece | Choice | Reason |
|---|---|---|
| Round grip | redrawn at every reset; half the draws in [low, 0.6], half in [0.6, 1.2] | every dog practises every level on every grip; extra weight on the slippery end |
| Wet patches | 12 round patches per tile (radius 0.5-1.8 m, fixed layout per tile, spawn spot kept dry); a foot inside an active patch gets the patch grip, every control step, per foot | real rubble has wet/dusty slabs next to dry ones; the dog must notice a slip mid-route, sometimes with some feet wet and some dry |
| How it's done | the Go1's feet have contact priority, so their friction is used for every foot contact: the step event rewrites each foot's friction (no physics recompute needed) | cheap, exact, and doesn't need new terrain geometry |
| Slippery level s (0-1) | low end of round grip 0.4 -> 0.2, active patches 25% -> 75%, patch grip 0.30-0.40 -> 0.15-0.25 | one knob for difficulty |
| Ramp | every 100 iterations: s +0.1 if the dogs' mean terrain row >= 4.5, -0.1 if < 3.5 | gradual, like the rubble ladder: harder only while they keep succeeding (Jay's "it will just fall" worry) |
| Payload | +0-2 kg on the trunk (point mass), per dog, once | water / radio / first-aid kit |
| Motor strength | PD gains x0.9-1.1, per dog, once | motors and batteries vary |
| Actor memory | 6 -> 15 control steps (0.12 s -> 0.3 s) | a slip develops over one step (~0.3-0.4 s for the Go1) |
| Critic | + each foot's true grip, + payload | privileged information: the critic can tell "fell because of ice" from "walked badly", which speeds up learning; the actor must feel it |
| Warm start | network surgery (runner.Stage3Runner): old 6 frames -> newest 6 of 15, the 9 older frames and the new critic inputs start at weight 0; critic warm-up 100 updates | keeps Run 9's skill; checked on CPU with a mock layout (same first-layer output to 8e-5) |

Kept from Run 9: all rewards (incl. head-up penalties), ladder + graduates
on rows 3.5-4, pushes every 1-3 s, gamma 0.995.

## How it learns to walk on ice without being told

The actor never sees the grip. It feels it: its memory holds joint angles,
joint speeds, its own commands and body tilt/turn rates. On a slippery patch
"I pushed the leg back" is not followed by the usual body motion, and that
mismatch is learnable. Falls cost a lot, so PPO pushes towards (a) a safer
default gait and (b) reacting to a felt slip (slow down, wider stance).
This is implicit adaptation (cf. RMA, Kumar et al. 2021).

## How we'll judge it

- Main exam as before (random grip 0.3-1.5 per dog), to check nothing was lost on normal ground.
- **Wet exam**: unseen 2027 at slippery level 1.0, Stage 3a vs Run 9.
- Friction sweep 1.0 / 0.6 / 0.45 / 0.3 / 0.2 against Run 9's.
- Fall analysis on dry and wet ground; mid-run wet exams; video on wet ground.

## Not done yet / later

- Wet patches are not drawn in the video (the heightfield has one texture); can be added as markers later.
- Payload and motor strength are drawn once per dog (changing body mass needs a physics recompute, too slow at every reset).
- Stage 3b: loose rubble (measure the simulation slow-down first).
- Optional ablation: "feel only" vs "feel + a wet-patch hint" in the height scan.
