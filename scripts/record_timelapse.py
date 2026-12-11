"""CCTV-style timelapse of robot dogs learning to walk.

One continuous recording: a fixed camera looks down at a fenced arena with
a few dogs. The simulation never cuts or restarts; the dogs' "brain"
(policy) is upgraded checkpoint by checkpoint as the video plays, so you see
the same dogs go from flopping to walking.

- Dogs keep their positions when the brain changes (only the controller swaps).
- Each dog is steered towards random spots inside its own patch of the arena,
  so it stays in view. If a dog falls over it respawns at its spot, exactly
  as it did during training.
- Labels: training iteration (top right), practice time so far (top left).

Run from ~/rescue-dog (GPU rendering through WSLg):

  MUJOCO_GL=glfw uv run python scripts/record_timelapse.py \
      --run-dir ~/mjlab/logs/rsl_rl/go1_velocity/2026-12-10_19-20-05

Useful options:
  --seconds-per-ckpt  Video seconds each checkpoint is used for (default 0.08,
                      so ~900 checkpoints -> ~75 s video)
  --stride            Use every Nth checkpoint (default 1 = all)
  --dogs              3 -> 3x3 = 9 dogs (default 3)
  --spacing           Metres between dogs' home spots (default 2.5)
  --elevation/--azimuth/--distance  Camera angle
  --width/--height    Video size (default 1280x720)
  --steps-per-iter    Env steps per training iteration (1024 envs x 24)
"""

import argparse
import math
import re
import time
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import mjlab.tasks  # noqa: F401  (fills the task registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import ViewerConfig


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--run-dir", required=True)
  p.add_argument("--task", default="Mjlab-Velocity-Flat-Unitree-Go1")
  p.add_argument("--seconds-per-ckpt", type=float, default=0.08)
  p.add_argument("--stride", type=int, default=1)
  p.add_argument("--hold-final", type=float, default=6.0,
                 help="Extra seconds at the end with the final brain")
  p.add_argument("--dogs", type=int, default=3, help="Dogs per side (3 -> 9 dogs)")
  p.add_argument("--spacing", type=float, default=2.5)
  p.add_argument("--speed", type=float, default=0.6, help="Commanded walking speed m/s")
  p.add_argument("--width", type=int, default=1280)
  p.add_argument("--height", type=int, default=720)
  p.add_argument("--elevation", type=float, default=-38.0)
  p.add_argument("--azimuth", type=float, default=135.0)
  p.add_argument("--distance", type=float, default=None)
  p.add_argument("--render-every", type=int, default=2)
  p.add_argument("--steps-per-iter", type=int, default=1024 * 24)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", default=None)
  return p.parse_args()


def checkpoints(run_dir: Path, stride: int) -> list[tuple[int, Path]]:
  found = []
  for f in run_dir.glob("model_*.pt"):
    m = re.fullmatch(r"model_(\d+)\.pt", f.name)
    if m:
      found.append((int(m.group(1)), f))
  found.sort()
  if not found:
    raise SystemExit(f"No model_*.pt in {run_dir}")
  picked = found[::stride]
  if picked[-1] != found[-1]:
    picked.append(found[-1])
  return picked


def load_font(size):
  for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
    try:
      return ImageFont.truetype(name, size)
    except OSError:
      pass
  return ImageFont.load_default(size=size)


def practice_text(iteration, steps_per_iter, dt):
  s = iteration * steps_per_iter * dt
  if s < 3600:
    return f"Practice: {s / 60:.0f} min"
  if s < 2 * 86400:
    return f"Practice: {s / 3600:.1f} hours"
  return f"Practice: {s / 86400:.1f} days"


def label(draw, xy, text, font, anchor):
  x, y = xy
  box = draw.textbbox((x, y), text, font=font, anchor=anchor)
  pad = 8
  draw.rounded_rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad),
                         radius=8, fill=(0, 0, 0, 140))
  draw.text((x, y), text, font=font, anchor=anchor, fill=(255, 255, 255, 255))


def add_box(scene, pos, half_size, rgba):
  if scene.ngeom >= scene.maxgeom:
    return
  scene.ngeom += 1
  g = scene.geoms[scene.ngeom - 1]
  mujoco.mjv_initGeom(
    g, mujoco.mjtGeom.mjGEOM_BOX.value, np.asarray(half_size, dtype=np.float64),
    np.asarray(pos, dtype=np.float64), np.eye(3).flatten(),
    np.asarray(rgba, dtype=np.float32),
  )
  g.category = mujoco.mjtCatBit.mjCAT_DECOR


def wrap(a):
  return (a + math.pi) % (2 * math.pi) - math.pi


def main():
  a = parse_args()
  torch.manual_seed(a.seed)
  run_dir = Path(a.run_dir).resolve()
  ckpts = checkpoints(run_dir, a.stride)
  n_dogs = a.dogs * a.dogs
  half = a.dogs * a.spacing / 2  # arena half-width
  print(f"[timelapse] {len(ckpts)} checkpoints, {n_dogs} dogs")

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env_cfg = load_env_cfg(a.task, play=True)
  agent_cfg = load_rl_cfg(a.task)
  env_cfg.scene.num_envs = n_dogs
  env_cfg.scene.env_spacing = a.spacing
  for c in env_cfg.commands.values():
    if hasattr(c, "debug_vis"):
      c.debug_vis = False
  env_cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.WORLD,
    width=a.width, height=a.height,
    lookat=(0.0, 0.0, 0.0),
    distance=a.distance or half * 2.6,
    elevation=a.elevation, azimuth=a.azimuth,
    max_extra_envs=n_dogs - 1,
    site_group=(0, 0, 0, 0, 0, 0),  # hide sensor/debug sites
  )

  base = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(a.task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  renderer = base._offline_renderer
  robot = base.scene["robot"]
  twist = base.command_manager.get_term("twist")
  origins = base.scene.env_origins[:, :2].clone()

  dt = base.step_dt
  sim_fps = round(1 / dt)
  fps = max(1, round(sim_fps / a.render_every))
  steps_per_ckpt = max(1, round(a.seconds_per_ckpt * sim_fps))
  final_steps = round(a.hold_final * sim_fps)

  # Wander targets: random spots within each dog's own patch.
  roam = a.spacing * 0.38
  targets = origins.clone()
  timers = torch.zeros(n_dogs, device=device)

  def new_targets(ids):
    r = roam * torch.sqrt(torch.rand(len(ids), device=device))
    th = torch.rand(len(ids), device=device) * 2 * math.pi
    targets[ids, 0] = origins[ids, 0] + r * torch.cos(th)
    targets[ids, 1] = origins[ids, 1] + r * torch.sin(th)
    timers[ids] = 3 + 4 * torch.rand(len(ids), device=device)

  new_targets(torch.arange(n_dogs, device=device))

  def steer():
    pos = robot.data.root_link_pos_w[:, :2]
    head = robot.data.heading_w
    d = targets - pos
    dist = d.norm(dim=1)
    timers.sub_(dt)
    redo = torch.nonzero((dist < 0.25) | (timers <= 0)).flatten()
    if len(redo):
      new_targets(redo)
      d = targets - pos
    err = torch.atan2(d[:, 1], d[:, 0]) - head
    err = (err + math.pi) % (2 * math.pi) - math.pi
    vx = a.speed * torch.clamp(torch.cos(err), min=0.0)
    wz = torch.clamp(1.5 * err, -0.5, 0.5)
    cmd = twist.vel_command_b
    cmd[:, 0] = vx
    cmd[:, 1] = 0.0
    cmd[:, 2] = wz

  # Fence (visual) just outside the dogs' patches.
  fence = half + 0.05
  walls = [
    ((fence, 0, 0.15), (0.04, fence, 0.15)),
    ((-fence, 0, 0.15), (0.04, fence, 0.15)),
    ((0, fence, 0.15), (fence, 0.04, 0.15)),
    ((0, -fence, 0.15), (fence, 0.04, 0.15)),
  ]

  font = load_font(max(18, a.height // 28))
  W, H, margin = a.width, a.height, a.height // 30
  out = Path(a.out) if a.out else run_dir / "timelapse_cctv.mp4"
  writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=9, macro_block_size=8)

  def frame(iteration):
    renderer.update(base.sim.data, debug_vis_callback=None)
    for pos, size in walls:
      add_box(renderer.renderer.scene, pos, size, (0.85, 0.55, 0.15, 1.0))
    img = Image.fromarray(renderer.render()).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    label(dr, (margin, margin), practice_text(iteration, a.steps_per_iter, dt), font, "la")
    label(dr, (W - margin, margin), f"Iteration {iteration}", font, "ra")
    img.alpha_composite(ov)
    writer.append_data(np.asarray(img.convert("RGB")))

  env.reset()
  step = 0
  total_steps = sum(n for _, _, n in [(0, 0, steps_per_ckpt)] * (len(ckpts) - 1)) + steps_per_ckpt + final_steps
  t0 = time.time()
  schedule = [(it, f, steps_per_ckpt) for it, f in ckpts]
  schedule[-1] = (schedule[-1][0], schedule[-1][1], steps_per_ckpt + final_steps)
  with torch.no_grad():
    for k, (it, f, n) in enumerate(schedule):
      runner.load(str(f), load_cfg={"actor": True}, strict=True, map_location=device)
      policy = runner.get_inference_policy(device=device)
      for _ in range(n):
        steer()
        obs = env.get_observations()
        _, _, dones, _ = env.step(policy(obs))
        fell = torch.nonzero(dones).flatten()
        if len(fell):
          new_targets(fell)
        # Safety net: a dog that wanders past the fence respawns at its spot.
        pos = robot.data.root_link_pos_w[:, :2]
        out_ids = torch.nonzero((pos.abs() > fence).any(dim=1)).flatten()
        if len(out_ids):
          base._reset_idx(out_ids)
          new_targets(out_ids)
        if step % a.render_every == 0:
          frame(it)
        step += 1
        if step % 50 == 0 or step == total_steps:
          el = time.time() - t0
          eta = el / step * (total_steps - step)
          print(f"[timelapse] iteration {it:5d} | {100 * step / total_steps:5.1f}% "
                f"| elapsed {el / 60:4.1f} min | ETA {eta / 60:4.1f} min", flush=True)

  writer.close()
  env.close()
  mtimes = [f.stat().st_mtime for _, f in ckpts]
  video_s = step * dt
  wall = mtimes[-1] - mtimes[0]
  if wall > 0:
    print(f"[timelapse] Real training time shown: {wall / 60:.1f} min "
          f"-> video {video_s:.0f} s (about {wall / max(video_s - a.hold_final, 1):.0f}x)")
  print(f"[timelapse] Saved {out}")


if __name__ == "__main__":
  main()