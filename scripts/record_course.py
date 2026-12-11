"""CCTV-style replay of A->B training on one course (Stage 1 onwards).

A fixed, high, angled camera watches ONE course: a blue start strip at A and an
orange finish zone with a beacon pole at B (the survivor). Many dogs start at A,
each in its own lane, and B is 7 m straight ahead of each dog's start spot.

The video is one continuous take: the dogs' brain (policy) is swapped for the
next checkpoint every few frames while they keep moving. The same rules as in
training apply: a dog that falls, strays from its corridor or times out
(20 s episode) is respawned at A and continues with the newest brain.

Each dog is its own simulation world, so dogs never bump into each other;
lanes keep them apart, but they can overlap visually while turning.

Run from ~/rescue-dog (GPU rendering through WSLg):

  uv run python scripts/record_course.py \
      --run-dir logs/rsl_rl/rescue_go1_goal/<run>

Useful options:
  --seconds-per-ckpt  Video seconds per checkpoint after --slow-until (default 0.1)
  --slow-until/--slow-seconds  More video time while learning happens: checkpoints
                      up to this iteration get --slow-seconds each (default 300, 0.35)
  --deterministic     Play the brain without its training noise (default: with noise,
                      as the dogs practised, so they look less robotic)
  --stride            Use every Nth checkpoint (default 1 = all)
  --hold-final        Extra seconds at the end with the final brain (default 12)
  --lanes/--rows      Dogs = lanes x rows (default 8 x 2 = 16 dogs)
  --course-length     A->B distance in metres (default 7)
  --elevation/--azimuth/--distance  Camera angle
  --preview           Save one still frame (PNG) to check the camera, then exit
  --preview-steps     Sim steps before that frame (50 = 1 s; default 25)
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import mjlab.tasks  # noqa: F401  (fills the task registry, loads our plugin)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import ViewerConfig

START_X = -4.0  # A relative to the tile centre (matches the task's START_OFFSET_X)


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--run-dir", required=True)
  p.add_argument("--task", default="RescueDog-Goal-Easy-Go1")
  p.add_argument("--seconds-per-ckpt", type=float, default=0.1)
  p.add_argument("--slow-until", type=int, default=300)
  p.add_argument("--slow-seconds", type=float, default=0.35)
  p.add_argument("--deterministic", action="store_true")
  p.add_argument("--stride", type=int, default=1)
  p.add_argument("--hold-final", type=float, default=12.0)
  p.add_argument("--lanes", type=int, default=8)
  p.add_argument("--rows", type=int, default=2)
  p.add_argument("--lane-width", type=float, default=5.0, help="Start line width (m)")
  p.add_argument("--course-length", type=float, default=7.0)
  p.add_argument("--terrain", default="flat", help="Sub-terrain name to show")
  p.add_argument("--width", type=int, default=1280)
  p.add_argument("--height", type=int, default=720)
  p.add_argument("--elevation", type=float, default=-42.0)
  p.add_argument("--azimuth", type=float, default=90.0)
  p.add_argument("--distance", type=float, default=10.5)
  p.add_argument("--lookat-x", type=float, default=0.3)
  p.add_argument("--render-every", type=int, default=2)
  p.add_argument("--steps-per-iter", type=int, default=1024 * 24)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--preview", action="store_true")
  p.add_argument("--preview-steps", type=int, default=25,
                 help="Sim steps (50 = 1 s) before the preview frame")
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


def add_geom(scene, gtype, pos, size, rgba):
  if scene.ngeom >= scene.maxgeom:
    return
  scene.ngeom += 1
  g = scene.geoms[scene.ngeom - 1]
  mujoco.mjv_initGeom(
    g, gtype.value, np.asarray(size, dtype=np.float64),
    np.asarray(pos, dtype=np.float64), np.eye(3).flatten(),
    np.asarray(rgba, dtype=np.float32),
  )
  g.category = mujoco.mjtCatBit.mjCAT_DECOR


def main():
  a = parse_args()
  torch.manual_seed(a.seed)
  run_dir = Path(a.run_dir).resolve()
  ckpts = checkpoints(run_dir, a.stride)
  n_dogs = a.lanes * a.rows
  print(f"[course] {len(ckpts)} checkpoints, {n_dogs} dogs")

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env_cfg = load_env_cfg(a.task, play=True)
  agent_cfg = load_rl_cfg(a.task)
  env_cfg.scene.num_envs = n_dogs

  # One course tile, shared by all dogs.
  gen = env_cfg.scene.terrain.terrain_generator
  gen.num_rows, gen.num_cols, gen.seed = 1, 1, a.seed
  gen.add_lights = False  # the extra overhead light washes the floor out to white
  gen.sub_terrains = {a.terrain: gen.sub_terrains[a.terrain]}
  gen.sub_terrains[a.terrain].proportion = 1.0

  # Every dog's B is course_length straight ahead of its own A (its lane).
  goal = env_cfg.commands["goal"]
  goal.goal_distance_range = (a.course_length, a.course_length)
  goal.goal_lateral_range = (0.0, 0.0)
  goal.debug_vis = False
  pr = env_cfg.events["reset_base"].params["pose_range"]
  pr["x"] = (START_X, START_X)
  pr["y"] = (0.0, 0.0)

  env_cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.WORLD,
    width=a.width, height=a.height,
    lookat=(a.lookat_x, 0.0, 0.0),
    distance=a.distance, elevation=a.elevation, azimuth=a.azimuth,
    max_extra_envs=n_dogs - 1,
    site_group=(0, 0, 0, 0, 0, 0),
  )

  base = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(a.task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  renderer = base._offline_renderer

  # Lanes: shift each dog's env origin sideways (and stagger the rows), so the
  # task's own reset and goal logic put A and B in that dog's lane.
  origins = base.scene.env_origins
  centre = origins[0].clone()
  ys = np.linspace(-a.lane_width / 2, a.lane_width / 2, n_dogs)
  order = np.argsort(np.arange(n_dogs) % a.rows, kind="stable")  # alternate rows
  for k, i in enumerate(order):
    row = i % a.rows
    origins[i] = centre
    origins[i, 1] += float(ys[k])
    origins[i, 0] += 0.6 * (row - (a.rows - 1) / 2)
  z0 = float(centre[2])
  ax = float(centre[0]) + START_X
  bx = ax + a.course_length

  dt = base.step_dt
  sim_fps = round(1 / dt)
  fps = max(1, round(sim_fps / a.render_every))
  steps_per_ckpt = max(1, round(a.seconds_per_ckpt * sim_fps))
  final_steps = round(a.hold_final * sim_fps)

  font = load_font(max(18, a.height // 28))
  W, margin = a.width, a.height // 30
  half_w = a.lane_width / 2 + 0.4

  def decorate(scene):
    # Start strip at A, finish zone and beacon at B.
    add_geom(scene, mujoco.mjtGeom.mjGEOM_BOX, (ax, 0, z0 + 0.005),
             (0.5, half_w, 0.005), (0.15, 0.45, 0.95, 0.55))
    add_geom(scene, mujoco.mjtGeom.mjGEOM_BOX, (bx + 0.3, 0, z0 + 0.005),
             (1.0, half_w, 0.005), (1.0, 0.5, 0.0, 0.45))
    add_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, (bx + 1.6, 0, z0 + 0.75),
             (0.05, 0.75, 0), (1.0, 0.45, 0.0, 1.0))
    add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, (bx + 1.6, 0, z0 + 1.6),
             (0.13, 0, 0), (1.0, 0.1, 0.1, 1.0))

  def render(iteration):
    renderer.update(base.sim.data, debug_vis_callback=None)
    decorate(renderer.renderer.scene)
    img = Image.fromarray(renderer.render()).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    label(dr, (margin, margin), practice_text(iteration, a.steps_per_iter, dt), font, "la")
    label(dr, (W - margin, margin), f"Iteration {iteration}", font, "ra")
    img.alpha_composite(ov)
    return np.asarray(img.convert("RGB"))

  env.reset()
  goal_term = base.command_manager.get_term("goal")
  # Stagger the dogs: each starts part-way through its 20 s episode clock, so
  # they time out and respawn at different moments instead of in waves.
  base.episode_length_buf[:] = torch.randint(
    0, base.max_episode_length // 2, (n_dogs,), device=base.device)

  def act(policy, obs):
    if a.deterministic:
      return policy(obs)
    return policy(obs, stochastic_output=True)  # same action noise as in training

  if a.preview:
    runner.load(str(ckpts[-1][1]), load_cfg={"actor": True}, strict=True,
                map_location=device)
    policy = runner.get_inference_policy(device=device)
    with torch.no_grad():
      for _ in range(a.preview_steps):
        env.step(act(policy, env.get_observations()))
    out = Path(a.out) if a.out else run_dir / "course_preview.png"
    Image.fromarray(render(ckpts[-1][0])).save(out)
    print(f"[course] Saved preview {out}")
    return

  out = Path(a.out) if a.out else run_dir / "course_cctv.mp4"
  writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=9, macro_block_size=8)
  slow_steps = max(1, round(a.slow_seconds * sim_fps))
  schedule = [(it, f, slow_steps if it <= a.slow_until else steps_per_ckpt)
              for it, f in ckpts]
  schedule[-1] = (schedule[-1][0], schedule[-1][1], schedule[-1][2] + final_steps)
  total_steps = sum(n for _, _, n in schedule)
  arrivals = 0
  step = 0
  t0 = time.time()
  with torch.no_grad():
    for it, f, n in schedule:
      runner.load(str(f), load_cfg={"actor": True}, strict=True, map_location=device)
      policy = runner.get_inference_policy(device=device)
      for _ in range(n):
        before = goal_term.reached.clone()
        env.step(act(policy, env.get_observations()))
        arrivals += int((goal_term.reached & ~before).sum())
        if step % a.render_every == 0:
          writer.append_data(render(it))
        step += 1
        if step % 50 == 0 or step == total_steps:
          el = time.time() - t0
          eta = el / step * (total_steps - step)
          print(f"[course] iteration {it:5d} | {100 * step / total_steps:5.1f}% "
                f"| arrivals so far {arrivals:4d} | elapsed {el / 60:4.1f} min "
                f"| ETA {eta / 60:4.1f} min", flush=True)

  writer.close()
  env.close()
  print(f"[course] Video length {step * dt:.0f} s, {arrivals} arrivals at B in total")
  print(f"[course] Saved {out}")


if __name__ == "__main__":
  main()
