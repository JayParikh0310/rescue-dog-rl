"""Record a "learning to walk" progress video from saved mjlab checkpoints.

Plays a series of checkpoints (model_0 -> final) one after another, a few
seconds each, with an on-screen label showing the training iteration and
how much simulated experience the robot had at that point. Everything is
stitched into ONE mp4.

Superseded by record_timelapse.py; kept for reference. Run from ~/rescue-dog:

  uv run python scripts/record_progress.py \
      --run-dir ~/mjlab/logs/rsl_rl/go1_velocity/2026-12-10_17-50-55

Options:
  --task           Task id (default: Mjlab-Velocity-Flat-Unitree-Go1)
  --checkpoints    Iterations to show, e.g. 0,50,100,200,500,1800
                   (default: picks ~10 spread out, more of the early ones)
  --seconds        Seconds of footage per checkpoint (default: 4)
  --num-envs       Robots simulated; the camera follows robot 0 (default: 16)
  --width/--height Video size (default: 1280x720)
  --steps-per-iter Env steps collected per training iteration, used only for
                   the "experience" label (default: 1024 envs x 24 = 24576)
  --render-every   Render 1 of every N sim steps (default 2 = 25 fps)
  --out            Output file (default: <run-dir>/learning_progress.mp4)
"""

import argparse
import re
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import mjlab.tasks  # noqa: F401  (fills the task registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--run-dir", required=True)
  p.add_argument("--task", default="Mjlab-Velocity-Flat-Unitree-Go1")
  p.add_argument("--checkpoints", default=None)
  p.add_argument("--seconds", type=float, default=4.0)
  p.add_argument("--num-envs", type=int, default=16)
  p.add_argument("--width", type=int, default=1280)
  p.add_argument("--height", type=int, default=720)
  p.add_argument("--render-every", type=int, default=2,
                 help="Render 1 of every N sim steps (2 = 25 fps video, half the work)")
  p.add_argument("--steps-per-iter", type=int, default=1024 * 24)
  p.add_argument("--title", default="Teaching a robot dog to walk with RL (PPO)")
  p.add_argument("--out", default=None)
  return p.parse_args()


def available_iters(run_dir: Path) -> list[int]:
  iters = []
  for f in run_dir.glob("model_*.pt"):
    m = re.fullmatch(r"model_(\d+)\.pt", f.name)
    if m:
      iters.append(int(m.group(1)))
  return sorted(iters)


def pick_iters(avail: list[int], wanted: str | None) -> list[int]:
  if wanted:
    req = [int(x) for x in wanted.split(",") if x.strip()]
    missing = [i for i in req if i not in avail]
    if missing:
      raise SystemExit(f"These checkpoints don't exist: {missing}. Have: {avail}")
    return req
  # Default: dense early (where the visible change happens), sparse later.
  targets = [0, 50, 100, 150, 200, 300, 450, 700, 1000, avail[-1]]
  chosen = []
  for t in targets:
    best = min(avail, key=lambda a: abs(a - t))
    if best not in chosen:
      chosen.append(best)
  return sorted(chosen)


def font(size: int):
  for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
    try:
      return ImageFont.truetype(name, size)
    except OSError:
      pass
  return ImageFont.load_default(size=size)


def experience_text(iteration: int, steps_per_iter: int, dt: float) -> str:
  seconds = iteration * steps_per_iter * dt
  if seconds < 60:
    return f"{seconds:.0f} s of robot experience"
  if seconds < 3600:
    return f"{seconds / 60:.0f} min of robot experience"
  if seconds < 86400 * 2:
    return f"{seconds / 3600:.1f} hours of robot experience"
  return f"{seconds / 86400:.1f} days of robot experience"


def make_overlay(w, h, iteration, final_iter, exp_text):
  """Transparent RGBA layer with the labels and a progress bar, drawn once per clip."""
  ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  d = ImageDraw.Draw(ov)
  big, small = font(int(h * 0.06)), font(int(h * 0.035))
  pad = int(h * 0.03)
  label = "Untrained (random policy)" if iteration == 0 else f"Training iteration {iteration}"
  d.rounded_rectangle((pad, pad, pad + int(w * 0.52), pad + int(h * 0.17)),
                      radius=12, fill=(0, 0, 0, 150))
  d.text((pad * 2, pad * 1.6), label, font=big, fill=(255, 255, 255, 255))
  d.text((pad * 2, pad * 1.6 + h * 0.075), exp_text, font=small, fill=(255, 215, 90, 255))
  # Progress bar along the bottom.
  bar_h = int(h * 0.02)
  y0 = h - pad - bar_h
  d.rectangle((pad, y0, w - pad, y0 + bar_h), fill=(255, 255, 255, 70))
  frac = iteration / max(final_iter, 1)
  d.rectangle((pad, y0, pad + int((w - 2 * pad) * frac), y0 + bar_h), fill=(90, 200, 120, 230))
  return ov


def title_frames(w, h, title, n):
  img = Image.new("RGB", (w, h), (18, 20, 26))
  d = ImageDraw.Draw(img)
  f = font(int(h * 0.065))
  tw = d.textlength(title, font=f)
  d.text(((w - tw) / 2, h * 0.44), title, font=f, fill=(255, 255, 255))
  arr = np.asarray(img)
  return [arr] * n


def main():
  args = parse_args()
  run_dir = Path(args.run_dir).resolve()
  avail = available_iters(run_dir)
  if not avail:
    raise SystemExit(f"No model_*.pt files in {run_dir}")
  iters = pick_iters(avail, args.checkpoints)
  print(f"[record] Checkpoints: {iters}")

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env_cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.viewer.width = args.width
  env_cfg.viewer.height = args.height

  base_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)

  dt = base_env.step_dt  # seconds of sim time per env step
  sim_fps = round(1.0 / dt)
  fps = max(1, round(sim_fps / args.render_every))  # keeps playback at real speed
  steps_per_clip = int(args.seconds * sim_fps)
  out = Path(args.out) if args.out else run_dir / "learning_progress.mp4"

  writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8,
                              macro_block_size=8)
  for fr in title_frames(args.width, args.height, args.title, int(2.5 * fps)):
    writer.append_data(fr)

  for it in iters:
    ckpt = run_dir / f"model_{it}.pt"
    print(f"[record] {ckpt.name} ...")
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    overlay = make_overlay(args.width, args.height, it, iters[-1],
                           experience_text(it, args.steps_per_iter, dt))
    env.reset()
    with torch.no_grad():
      for step in range(steps_per_clip):
        obs = env.get_observations()
        _, _, dones, _ = env.step(policy(obs))
        reset_fn = getattr(policy, "reset", None)
        if reset_fn is not None:
          reset_fn(dones)
        if step % args.render_every:
          continue
        frame = base_env.render()
        img = Image.fromarray(frame).convert("RGBA")
        img.alpha_composite(overlay)
        writer.append_data(np.asarray(img.convert("RGB")))

  writer.close()
  env.close()
  print(f"[record] Saved {out}")


if __name__ == "__main__":
  main()