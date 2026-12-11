# Rescue Dog RL

A simulated search-and-rescue robot dog (Unitree Go1, in
[mjlab](https://github.com/mujocolab/mjlab) / MuJoCo Warp) that uses
reinforcement learning (PPO) to cross collapsed-building rubble from a start
point **A** to a survivor at point **B**. Training follows an easy-to-hard
curriculum of rubble levels. Simulation only.

RL course project (Winter 2026–27), VIT Vellore.

## Status

- [x] Project setup (uv project, mjlab task plugin)
- [ ] Stage 1: A→B goal reaching on easy terrain
- [ ] Stage 2: rubble levels with automatic curriculum
- [ ] Stage 3: realistic physics (friction, payload, pushes, loose rubble)
- [ ] Stage 4: showcase CCTV videos
- [ ] Stage 5: algorithm comparison (PPO vs off-policy) and ablations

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

# CCTV-style timelapse of training (policy hot-swapped per checkpoint)
uv run python scripts/record_timelapse.py --run-dir logs/rsl_rl/<experiment>/<run>
```

Task ids will be filled in as stages are completed.

## Layout

```
src/rescue_dog/tasks/   task definitions (registered with mjlab)
scripts/                video recording and evaluation scripts
docs/log.md             log of every training run
docs/concepts.md        plain-English notes on the RL concepts used
```
