# Rescue Dog RL

A simulated search-and-rescue robot dog (Unitree Go1, in
[mjlab](https://github.com/mujocolab/mjlab) / MuJoCo Warp) that uses
reinforcement learning (PPO) to cross collapsed-building rubble from a start
point **A** to a survivor at point **B**. Training follows an easy-to-hard
curriculum of rubble levels. Simulation only.

RL course project (Winter 2026–27), VIT Vellore.

## Status

- [x] Project setup (uv project, mjlab task plugin)
- [x] Stage 1: A→B goal reaching on easy terrain (`RescueDog-Goal-Easy-Go1`, test run: 91% reach B)
- [x] Stage 2a: follow waypoint routes on easy terrain (`RescueDog-Route-Easy-Go1`, test run: 88% finish routes)
- [ ] Stage 2b: rubble levels 0–4 with automatic curriculum
- [ ] Stage 2c: levels 5–8 (gaps, ledges, overhangs, pits/drops)
- [ ] Stage 3: realistic physics (friction, payload, pushes, loose rubble)
- [ ] Stage 5: algorithm comparison (PPO vs off-policy) and ablations
- [ ] Stage 6: drone route planning for several dogs
- [ ] Stage 4: final showcase videos (and optional Blender render)
- [ ] Stage 7 (stretch): several dogs in one world

Full plan with goals and estimates: [docs/roadmap.md](docs/roadmap.md).

## Install

Needs a local mjlab checkout next to this folder (`../mjlab`), an NVIDIA GPU
and [uv](https://docs.astral.sh/uv/).

```bash
cd ~/rescue-dog
uv sync
uv run list-envs        # our tasks are listed alongside mjlab's built-in ones
```

Our tasks are registered through mjlab's plugin system: the
`[project.entry-points."mjlab.tasks"]` entry in `pyproject.toml` makes mjlab
import `rescue_dog.tasks` on startup.

On WSL2, render on the GPU (otherwise MuJoCo falls back to slow CPU rendering):

```bash
export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MUJOCO_GL=glfw
```

## Train, replay, record

```bash
# Train (logs and checkpoints go to logs/rsl_rl/<experiment>/<date_time>/)
WANDB_MODE=offline uv run train <Task-Id> --env.scene.num-envs 1024

# Replay a trained policy
uv run play <Task-Id> --checkpoint-file logs/rsl_rl/<experiment>/<run>/model_<N>.pt

# CCTV-style course video: many dogs on one A->B course, brain hot-swapped
# every checkpoint (save often: --agent.save-interval 2)
uv run python scripts/record_course.py --run-dir logs/rsl_rl/rescue_go1_goal/<run>
#   add --preview to render one still frame first and check the camera

# Look at the rubble levels (gallery, close-ups, stats, optional walk test)
uv run python scripts/rubble_gallery.py --out-dir videos/rubble_check --checkpoint <model.pt>

# Top-down route video: coloured dogs, each with its own coloured route
uv run python scripts/record_routes.py --run-dir logs/rsl_rl/rescue_go1_route/<run>

# Older free-walking timelapse (velocity task)
uv run python scripts/record_timelapse.py --run-dir <run-dir>
```

| Task id | Stage | What |
|---|---|---|
| `RescueDog-Goal-Easy-Go1` | 1 | Walk from A to B (5–8 m) on flat / gently bumpy ground and stay at B |
| `RescueDog-Route-Easy-Go1` | 2a | Follow a route of 2–5 waypoints (6–30 m) and stay at the last one |
| `RescueDog-Route-Rubble-Go1` | 2b | Same routes across rubble piles (levels 0–4, real 3D debris from level 2) with an automatic level curriculum (not trained yet) |

Example (Stage 1, ~12 min):

```bash
WANDB_MODE=offline uv run train RescueDog-Goal-Easy-Go1 --env.scene.num-envs 1024 \
  --agent.max-iterations 700 --agent.save-interval 2 --agent.logger tensorboard
```

## Layout

```
src/rescue_dog/tasks/   task definitions (registered with mjlab)
scripts/                video recording and evaluation scripts
docs/log.md             log of every training run
docs/concepts.md        plain-English notes on the RL concepts used
docs/design.md          design decisions and their reasons
docs/roadmap.md         stages, goals and order
```
