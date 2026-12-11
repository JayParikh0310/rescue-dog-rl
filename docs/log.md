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
