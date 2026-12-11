"""Top-down replay of route-following training (Stage 2 onwards): "the drone's view".

A fixed camera looks straight down on one large area. Each dog has its own
colour, a coloured ring under it, and its own route in the same colour:
small markers for the intermediate waypoints, a tall beacon for the final one
(the survivor), and a faint line linking them (the planned path). Waypoints
already passed fade out.

As in training, every episode draws a new random route; a dog that falls,
leaves its route or runs out of time respawns with the newest brain, which is
hot-swapped from checkpoint to checkpoint while the dogs keep moving.

Dogs are separate simulation worlds, so they pass through each other where
routes cross.

Run from ~/rescue-dog:

  uv run python scripts/record_routes.py --run-dir logs/rsl_rl/rescue_go1_route/<run>

Options: --dogs (8), --ring (start spots on a circle of this radius, m),
--slow-until/--slow-seconds/--seconds-per-ckpt (pacing, as record_course.py),
--deterministic, --preview (one still frame, after --preview-steps).
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from record_course import add_geom, checkpoints, label, load_font, practice_text

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import ViewerConfig

PALETTE = [
  (0.90, 0.15, 0.15), (0.15, 0.45, 0.95), (0.15, 0.75, 0.25), (1.00, 0.55, 0.00),
  (0.60, 0.25, 0.85), (0.00, 0.80, 0.85), (0.95, 0.85, 0.10), (0.95, 0.40, 0.70),
  (0.55, 0.35, 0.15), (0.40, 0.40, 0.40),
]


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--run-dir", required=True)
  p.add_argument("--task", default="RescueDog-Route-Easy-Go1")
  p.add_argument("--dogs", type=int, default=8)
  p.add_argument("--ring", type=float, default=4.0)
  p.add_argument("--area", type=float, default=30.0, help="Side of the flat area (m)")
  p.add_argument("--seconds-per-ckpt", type=float, default=0.1)
  p.add_argument("--slow-until", type=int, default=300)
  p.add_argument("--slow-seconds", type=float, default=0.3)
  p.add_argument("--hold-final", type=float, default=15.0)
  p.add_argument("--stride", type=int, default=1)
  p.add_argument("--width", type=int, default=1920)
  p.add_argument("--height", type=int, default=1080)
  p.add_argument("--distance", type=float, default=22.0)
  p.add_argument("--elevation", type=float, default=-70.0)
  p.add_argument("--render-every", type=int, default=2)
  p.add_argument("--steps-per-iter", type=int, default=1024 * 24)
  p.add_argument("--deterministic", action="store_true")
  p.add_argument("--preview", action="store_true")
  p.add_argument("--preview-steps", type=int, default=200)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", default=None)
  return p.parse_args()


def connector(scene, a, b, width, rgba):
  if scene.ngeom >= scene.maxgeom:
    return
  scene.ngeom += 1
  g = scene.geoms[scene.ngeom - 1]
  mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE.value, np.zeros(3), np.zeros(3),
                      np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
  mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE.value, width,
                       np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
  g.category = mujoco.mjtCatBit.mjCAT_DECOR


def main():
  a = parse_args()
  torch.manual_seed(a.seed)
  run_dir = Path(a.run_dir).resolve()
  ckpts = checkpoints(run_dir, a.stride)
  n = a.dogs
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  print(f"[routes] {len(ckpts)} checkpoints, {n} dogs")

  cfg = load_env_cfg(a.task, play=True)
  agent_cfg = load_rl_cfg(a.task)
  cfg.scene.num_envs = n
  gen = cfg.scene.terrain.terrain_generator
  gen.num_rows, gen.num_cols, gen.seed, gen.add_lights = 1, 1, a.seed, False
  gen.size = (a.area, a.area)
  gen.sub_terrains = {"flat": gen.sub_terrains["flat"]}
  cfg.commands["route"].debug_vis = False
  cfg.viewer = ViewerConfig(
    origin_type=ViewerConfig.OriginType.WORLD, width=a.width, height=a.height,
    lookat=(0.0, 0.0, 0.0), distance=a.distance, elevation=a.elevation, azimuth=90.0,
    max_extra_envs=n - 1, site_group=(0, 0, 0, 0, 0, 0),
  )
  base = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(a.task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=device)

  # Start spots on a circle, so routes fan out from a shared start area.
  origins = base.scene.env_origins
  centre = origins[0].clone()
  for i in range(n):
    ang = 2 * math.pi * i / n
    origins[i] = centre
    origins[i, 0] += a.ring * math.cos(ang)
    origins[i, 1] += a.ring * math.sin(ang)
  env.reset()
  base.episode_length_buf[:] = torch.randint(0, 200, (n,), device=device)
  route = base.command_manager.get_term("route")
  robot = base.scene["robot"]

  r = base._offline_renderer
  # Robot geoms in the renderer's model: everything attached under the trunk.
  model = r._model
  trunk = next(b for b in range(model.nbody) if model.body(b).name.endswith("trunk"))
  robot_geom = np.isin(model.body_rootid[model.geom_bodyid], [trunk])
  colors = [PALETTE[i % len(PALETTE)] for i in range(n)]
  z0 = float(centre[2])

  def tint(scene, start, color):
    for k in range(start, scene.ngeom):
      g = scene.geoms[k]
      if g.objtype == mujoco.mjtObj.mjOBJ_GEOM and 0 <= g.objid < len(robot_geom) and robot_geom[g.objid]:
        g.rgba[:3] = 0.35 * np.asarray(g.rgba[:3]) + 0.65 * np.asarray(color)

  def draw_scene():
    # Same as OffscreenRenderer.update(), plus a colour per dog.
    if r._env_ids is None:
      r._env_ids = r._get_env_ids(r._cfg, base.scene.env_origins.cpu().numpy())
    data = base.sim.data
    ids = r._env_ids
    r._sync_model_fields(ids[0])
    r._sync_data_fields(data, ids[0])
    r._renderer.update_scene(r._data, camera=r._cam, scene_option=r._opt)
    scene = r._renderer.scene
    tint(scene, 0, colors[ids[0]])
    for e in ids[1:]:
      start = scene.ngeom
      r._sync_model_fields(e)
      r._sync_data_fields(data, e)
      mujoco.mjv_addGeoms(model, r._data, r._opt, r._pert, r._catmask.value, scene)
      tint(scene, start, colors[e])
    # Routes, rings and beacons.
    wps = route.waypoints_w.cpu().numpy()
    cnt = route.num_waypoints.cpu().numpy()
    idx = route.idx.cpu().numpy()
    fin = route.finished.cpu().numpy()
    starts = route.start_w.cpu().numpy()
    pos = robot.data.root_link_pos_w.cpu().numpy()
    for i in range(n):
      c = colors[i]
      pts = [starts[i]] + [wps[i, j] for j in range(cnt[i])]
      for j in range(len(pts) - 1):
        passed = j < idx[i] or fin[i]
        connector(scene, pts[j] + [0, 0, 0.02], pts[j + 1] + [0, 0, 0.02], 0.03,
                  (*c, 0.12 if passed else 0.35))
      for j in range(cnt[i]):
        p = wps[i, j]
        if j == cnt[i] - 1:
          add_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, p + [0, 0, 0.6], (0.07, 0.6, 0), (*c, 1.0))
          add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, p + [0, 0, 1.3], (0.22, 0, 0), (*c, 1.0))
          add_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, p + [0, 0, 0.01], (0.5, 0.01, 0), (*c, 0.35))
        else:
          passed = j < idx[i] or fin[i]
          add_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, p + [0, 0, 0.01], (0.22, 0.01, 0),
                   (*c, 0.15 if passed else 0.55))
      add_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, (pos[i, 0], pos[i, 1], z0 + 0.015),
               (0.45, 0.005, 0), (*c, 0.5))

  dt = base.step_dt
  sim_fps = round(1 / dt)
  fps = max(1, round(sim_fps / a.render_every))
  font = load_font(max(18, a.height // 28))
  W, margin = a.width, a.height // 30

  def render(iteration):
    draw_scene()
    img = Image.fromarray(r._renderer.render()).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    label(d, (margin, margin), practice_text(iteration, a.steps_per_iter, dt), font, "la")
    label(d, (W - margin, margin), f"Iteration {iteration}", font, "ra")
    img.alpha_composite(ov)
    return np.asarray(img.convert("RGB"))

  def act(policy, obs):
    return policy(obs) if a.deterministic else policy(obs, stochastic_output=True)

  if a.preview:
    runner.load(str(ckpts[-1][1]), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    with torch.no_grad():
      for _ in range(a.preview_steps):
        env.step(act(policy, env.get_observations()))
    out = Path(a.out) if a.out else run_dir / "routes_preview.png"
    Image.fromarray(render(ckpts[-1][0])).save(out)
    print(f"[routes] Saved preview {out}")
    return

  out = Path(a.out) if a.out else run_dir / "routes_topdown.mp4"
  writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=8)
  slow = max(1, round(a.slow_seconds * sim_fps))
  fast = max(1, round(a.seconds_per_ckpt * sim_fps))
  schedule = [(it, f, slow if it <= a.slow_until else fast) for it, f in ckpts]
  schedule[-1] = (schedule[-1][0], schedule[-1][1], schedule[-1][2] + round(a.hold_final * sim_fps))
  total = sum(s for _, _, s in schedule)
  finished = 0
  step = 0
  t0 = time.time()
  with torch.no_grad():
    for it, f, steps in schedule:
      runner.load(str(f), load_cfg={"actor": True}, strict=True, map_location=device)
      policy = runner.get_inference_policy(device=device)
      for _ in range(steps):
        before = route.finished.clone()
        env.step(act(policy, env.get_observations()))
        finished += int((route.finished & ~before).sum())
        if step % a.render_every == 0:
          writer.append_data(render(it))
        step += 1
        if step % 50 == 0 or step == total:
          el = time.time() - t0
          print(f"[routes] iteration {it:5d} | {100 * step / total:5.1f}% | routes finished "
                f"{finished:4d} | elapsed {el / 60:4.1f} min | ETA {el / step * (total - step) / 60:4.1f} min",
                flush=True)
  writer.close()
  env.close()
  print(f"[routes] Video length {step * dt:.0f} s, {finished} routes finished")
  print(f"[routes] Saved {out}")


if __name__ == "__main__":
  main()
