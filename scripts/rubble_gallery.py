"""Look at the Stage 2b rubble before training on it.

Builds the rubble task's terrain grid (rows = levels 0-4, columns = random
variants), puts one dog on every tile, and writes into --out-dir:

  gallery.png     every level x every variant, angled view (the dog at the
                  tile centre is there for scale)
  closeups.png    close view of the tallest obstacle of each level, next to an
                  orange pole as tall as the Go1's body (27 cm)
  terrain_stats.txt  per level: heights, biggest single step, share of the
                  tile covered, mix of patch levels, and a crossability check
                  (how much of the tile a dog can reach from the centre with
                  steps <= 0.30 m, and with steps <= 0.12 m = "easy detour")
  walk_test.mp4   (only with --checkpoint) the given brain, e.g. the Stage 2a
                  dog, walking routes on levels 0-4 side by side for --seconds

  --skills        Stage 2b v2: one column per skill tile type (rough, slopes,
                  steps, objects, mixed) instead of random variants; stats per
                  skill. Close-ups use the mixed column; no walk test.

Usage:
  uv run python scripts/rubble_gallery.py --out-dir videos/rubble_check \\
      --checkpoint logs/rsl_rl/rescue_go1_route/<2a run>/model_549.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from scipy import ndimage
from PIL import Image, ImageDraw

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer import ViewerConfig

sys.path.insert(0, str(Path(__file__).parent))
from record_course import add_geom, label, load_font  # noqa: E402

from rescue_dog.tasks.route.env_cfg import (  # noqa: E402
  SKILL_TYPES,
  rubble_route_terrain_cfg,
  skill_route_terrain_cfg,
)
from rescue_dog.terrains.rubble import SKILLS, STEP_CAP, build_rubble  # noqa: E402

TASK = "RescueDog-Route-Rubble-Go1"
LEVELS = 5
DOG_COLORS = [(1.0, 0.25, 0.2, 1), (0.2, 0.6, 1.0, 1), (1.0, 0.85, 0.1, 1),
              (0.3, 0.9, 0.4, 1)]


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--out-dir", default="videos/rubble_check")
  p.add_argument("--variants", type=int, default=3)
  p.add_argument("--seed", type=int, default=7)
  p.add_argument("--checkpoint", default=None)
  p.add_argument("--dogs-per-tile", type=int, default=8,
                 help="walk test: dogs per tile (the video shows 3 per level)")
  p.add_argument("--seconds", type=float, default=45.0)
  p.add_argument("--stats-tiles", type=int, default=20)
  p.add_argument("--skills", action="store_true", help="one column per skill type (Stage 2b v2)")
  return p.parse_args()


# --- terrain statistics (no simulation needed) -------------------------------

def reachable_share(h: np.ndarray, max_step: float) -> float:
  """Share of the tile reachable from the centre moving between neighbouring
  5 cm cells whose height differs by at most max_step."""
  n = h.shape[0]
  seen = np.zeros_like(h, dtype=bool)
  c = n // 2
  q = deque([(c, c)])
  seen[c, c] = True
  while q:
    i, j = q.popleft()
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
      a, b = i + di, j + dj
      if 0 <= a < n and 0 <= b < n and not seen[a, b] and abs(h[a, b] - h[i, j]) <= max_step:
        seen[a, b] = True
        q.append((a, b))
  return float(seen.mean())


def terrain_stats(n_tiles: int, seed: int, skill: str = "mixed") -> str:
  rng = np.random.default_rng(seed)
  cap = SKILLS[skill].block_cap if skill == "steps" else STEP_CAP
  lines = [f"[{skill}] level | pile height | step cap | biggest step (99.99% / max) | 3D pieces"
           " | patches: at level / one below / easier"
           " | reachable (steps<=0.30 m) | reachable (steps<=0.12 m) | tile-edge height (seam)"]
  for lv in range(LEVELS):
    mh, st, sx, npc, at, below, easier, r30, r12, seam = ([] for _ in range(10))
    for _ in range(n_tiles):
      tile = build_rubble(lv, 16.0, rng, skill=skill)
      h, pl = tile.heights, tile.patch_levels
      rim = np.concatenate([h[0], h[-1], h[:, 0], h[:, -1]])
      seam.append(np.abs(rim).max())  # neighbouring tiles all have their edge at 0
      d = np.concatenate([np.abs(np.diff(h, axis=0)).ravel(), np.abs(np.diff(h, axis=1)).ravel()])
      mh.append(h.max() - h.min()); st.append(np.percentile(d, 99.99)); sx.append(d.max())
      npc.append(len(tile.pieces))
      at.append(np.mean(pl == lv)); below.append(np.mean(pl == lv - 1) if lv else 0)
      easier.append(np.mean(pl < lv - 1) if lv > 1 else 0)
      hs = h[::2, ::2]  # 10 cm grid keeps the flood fill quick
      r30.append(reachable_share(hs, 0.30)); r12.append(reachable_share(hs, 0.12))
    lines.append(f"  {lv}   | {np.mean(mh):.2f} m (max {np.max(mh):.2f}) | {cap[lv]:.2f} m"
                 f" | {np.mean(st):.2f} / {np.max(sx):.2f} m | {np.mean(npc):.0f}"
                 f" | {np.mean(at):.0%} / {np.mean(below):.0%} / {np.mean(easier):.0%}"
                 f" | {np.mean(r30):.0%} (min {np.min(r30):.0%}) | {np.mean(r12):.0%} (min {np.min(r12):.0%})"
                 f" | max {100 * np.max(seam):.0f} cm")
  return "\n".join(lines)


# --- rendering helpers --------------------------------------------------------

def hfield_tiles(model: mujoco.MjModel, data: mujoco.MjData):
  """(centre_xy, heights[y, x], half_size) for every heightfield tile."""
  out = []
  for g in range(model.ngeom):
    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_HFIELD:
      continue
    hf = model.geom_dataid[g]
    nr, nc = model.hfield_nrow[hf], model.hfield_ncol[hf]
    adr = model.hfield_adr[hf]
    h = model.hfield_data[adr:adr + nr * nc].reshape(nr, nc) * model.hfield_size[hf][2]
    out.append((data.geom_xpos[g][:2].copy(), h + data.geom_xpos[g][2],
                model.hfield_size[hf][:2].copy()))
  return out


def set_cam(renderer, lookat, distance, elevation, azimuth):
  cam = renderer._cam
  cam.lookat[:] = lookat
  cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth


def shot(renderer, sim_data, env_ids, decorate=None) -> Image.Image:
  renderer._env_ids = tuple(int(i) for i in env_ids)
  renderer.update(sim_data, debug_vis_callback=None)
  if decorate is not None:
    decorate(renderer.renderer.scene)
  return Image.fromarray(renderer.render()).convert("RGBA")


def caption(img: Image.Image, text: str, font, corner="tl"):
  d = ImageDraw.Draw(img)
  m = 18
  xy, anchor = ((m, m), "lt") if corner == "tl" else ((img.width - m, m), "rt")
  label(d, xy, text, font, anchor)
  return img


def main():
  a = parse_args()
  out = Path(a.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(a.seed)
  t0 = time.time()

  print("[rubble] terrain statistics ...", flush=True)
  if a.skills:
    a.variants = len(SKILL_TYPES)
    stats = "\n\n".join(terrain_stats(a.stats_tiles, a.seed, sk) for sk in SKILL_TYPES)
  else:
    stats = terrain_stats(a.stats_tiles, a.seed)
  (out / "terrain_stats.txt").write_text(stats + "\n")
  print(stats)

  W, H = 960, 540
  if a.skills and a.checkpoint:
    print("[rubble] --skills has no walk test; ignoring --checkpoint")
    a.checkpoint = None
  per_tile = a.dogs_per_tile if a.checkpoint else 1
  cfg = load_env_cfg(TASK, play=True)
  if a.skills:
    cfg.scene.terrain.terrain_generator = skill_route_terrain_cfg(columns=SKILL_TYPES, seed=a.seed)
  else:
    cfg.scene.terrain.terrain_generator = rubble_route_terrain_cfg(num_cols=a.variants, seed=a.seed)
  cfg.scene.terrain.terrain_generator.add_lights = False
  cfg.curriculum = {}  # dogs stay on their tile
  n_tiles = LEVELS * a.variants
  cfg.scene.num_envs = n_tiles * per_tile
  cfg.commands["route"].debug_vis = False
  cfg.viewer = ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, width=W, height=H,
                            max_extra_envs=0, site_group=(0, 0, 0, 0, 0, 0))
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
  env = RslRlVecEnvWrapper(base)
  terrain = base.scene.terrain
  tile_of = torch.arange(cfg.scene.num_envs, device=base.device) // per_tile
  terrain.terrain_levels[:] = tile_of // a.variants
  terrain.terrain_types[:] = tile_of % a.variants
  base.scene.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
  env.reset()
  renderer = base._offline_renderer
  sim_data = base.sim.data
  origins = terrain.terrain_origins.cpu().numpy()  # [level, variant, 3]
  font = load_font(26)

  # Settle the dogs for a moment (zero actions = default standing pose).
  with torch.no_grad():
    for _ in range(25):
      env.step(torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device))

  print("[rubble] gallery ...", flush=True)
  dogs_on = lambda lv, v: [i for i in range(base.num_envs)  # noqa: E731
                           if int(tile_of[i]) == lv * a.variants + v][:1]
  cells = []
  for lv in range(LEVELS):
    row = []
    for v in range(a.variants):
      set_cam(renderer, origins[lv, v] + [1.5, 1.5, 0.0], 14.0, -30.0, 225.0)
      img = shot(renderer, sim_data, dogs_on(lv, v))
      name = SKILL_TYPES[v] if a.skills else f"variant {v + 1}"
      row.append(caption(img, f"Level {lv}  ·  {name}", font))
    cells.append(row)
  sheet = Image.new("RGB", (W * a.variants, H * LEVELS))
  for lv, row in enumerate(cells):
    for v, img in enumerate(row):
      sheet.paste(img.convert("RGB"), (v * W, lv * H))
  sheet.save(out / "gallery.png")

  print("[rubble] close-ups ...", flush=True)
  mjd = mujoco.MjData(renderer._model)
  mujoco.mj_forward(renderer._model, mjd)
  tiles = hfield_tiles(renderer._model, mjd)
  ups = []
  close_col = SKILL_TYPES.index("mixed") if a.skills else 0
  for lv in range(1, LEVELS):
    centre = origins[lv, close_col][:2]
    xy, h, half = min(tiles, key=lambda t: np.linalg.norm(t[0] - centre))
    nr, nc = h.shape
    # biggest single step: height difference between neighbouring 5 cm cells
    dx = np.abs(np.diff(h, axis=0))[:, :-1]
    dy = np.abs(np.diff(h, axis=1))[:-1, :]
    st = np.maximum(dx, dy)
    st[:30, :] = st[-30:, :] = 0; st[:, :30] = st[:, -30:] = 0  # inside the tile
    r, c = np.unravel_index(np.argmax(st), st.shape)
    r2, c2 = (r + 1, c) if dx[r, c] >= dy[r, c] else (r, c + 1)
    a_, b_ = h[r, c], h[r2, c2]
    top, low = float(max(a_, b_)), float(min(a_, b_))
    lr, lc = (r, c) if a_ < b_ else (r2, c2)
    cell = lambda rr, cc: (xy[0] - half[0] + cc * 2 * half[0] / (nc - 1),  # noqa: E731
                           xy[1] - half[1] + rr * 2 * half[1] / (nr - 1))
    px, py = cell(r, c)
    hr, hc = (r2, c2) if (lr, lc) == (r, c) else (r, c)  # the high cell
    qr = int(np.clip(lr + 6 * (lr - hr), 0, nr - 1))  # 30 cm out on the low side
    qc = int(np.clip(lc + 6 * (lc - hc), 0, nc - 1))
    qx, qy = cell(qr, qc)
    pole = np.array([qx, qy, float(h[qr, qc])])  # pole stands on the ground beside the step
    def deco(scene, pole=pole):
      add_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, pole + [0, 0, 0.135], [0.03, 0.135, 0],
               (1.0, 0.5, 0.0, 1.0))
    set_cam(renderer, [px, py, (top + low) / 2], 3.0, -20.0, 225.0)
    img = shot(renderer, sim_data, dogs_on(0, 0), deco)  # renderer needs one dog; it's far away
    ups.append(caption(img, f"Level {lv}: biggest single step {100 * (top - low):.0f} cm"
                            f" (cap {100 * STEP_CAP[lv]:.0f} cm)", font))
    d_ = ImageDraw.Draw(ups[-1])
    label(d_, (W - 18, H - 18), "orange pole = dog's body height (27 cm)", load_font(20), "rb")
  cs = Image.new("RGB", (W * 2, H * 2))
  for k, img in enumerate(ups):
    cs.paste(img.convert("RGB"), ((k % 2) * W, (k // 2) * H))
  cs.save(out / "closeups.png")

  if a.checkpoint:
    print(f"[rubble] walk test ({per_tile * a.variants} dogs per level) ...")
    agent = load_rl_cfg(TASK)
    runner = MjlabOnPolicyRunner(env, asdict(agent), device="cuda:0")
    runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    route = base.command_manager.get_term("route")
    pw, ph = 640, 360
    fps, every = 12.5, 4  # every 4th physics step: half the rendering work
    steps = int(a.seconds / base.step_dt)
    finished = np.zeros(LEVELS, int)  # survivor reached (counted on arrival)
    failed = np.zeros(LEVELS, int)  # fell / left the route
    timed_out = np.zeros(LEVELS, int)
    arrived = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    lv_of = (tile_of // a.variants).cpu().numpy()
    writer = imageio.get_writer(out / "walk_test.mp4", fps=fps, codec="libx264", quality=8,
                                macro_block_size=8)
    panel_ids = {lv: [lv * a.variants * per_tile + k for k in range(min(3, per_tile))]
                 for lv in range(LEVELS)}
    small = load_font(20)
    env.reset()
    obs = env.get_observations()
    t_walk = time.time()
    with torch.no_grad():
      for k in range(steps):
        obs, _, dones, _ = env.step(policy(obs))
        d = dones.bool()
        if d.any():
          term = base.termination_manager.terminated.cpu().numpy()
          arr = arrived.cpu().numpy()
          for i in torch.nonzero(d).flatten().tolist():
            if not arr[i]:
              (failed if term[i] else timed_out)[lv_of[i]] += 1
          arrived[d] = False
        # count each arrival once (first step after reaching the survivor)
        new = (route.time_at_goal > 0) & (route.time_at_goal <= base.step_dt + 1e-6) & ~arrived
        arrived |= new
        for i in torch.nonzero(new).flatten().tolist():
          finished[lv_of[i]] += 1
        if k % every:
          continue
        frame = Image.new("RGB", (pw * 3, ph * 2), (30, 30, 30))
        wps = route.waypoints_w.cpu().numpy()
        nwp = route.num_waypoints.cpu().numpy()
        cur = route.idx.cpu().numpy()
        for lv in range(LEVELS):
          ids = panel_ids[lv]

          def deco(scene, ids=ids):
            for n_, i in enumerate(ids):
              col = DOG_COLORS[n_ % len(DOG_COLORS)]
              for j in range(cur[i], nwp[i]):
                p = wps[i, j]
                final = j == nwp[i] - 1
                hgt = 0.8 if final else 0.25
                add_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, p + [0, 0, hgt / 2 + 0.3],
                         [0.06 if final else 0.04, hgt / 2, 0], col)
          set_cam(renderer, origins[lv, 0] + [1.0, 1.0, 0.0], 15.0, -40.0, 225.0)
          img = shot(renderer, sim_data, ids, deco).resize((pw, ph))
          caption(img, f"Level {lv}   all {per_tile * a.variants} dogs: reached {finished[lv]}"
                       f"   fell {failed[lv]}", small)
          frame.paste(img.convert("RGB"), ((lv % 3) * pw, (lv // 3) * ph))
        info = ImageDraw.Draw(frame)
        tx, ty = 2 * pw + 24, ph + 30
        for line in ["Stage 2a brain on rubble", "(never trained on it)", "",
                     f"time {k * base.step_dt:5.1f} s", "3 of the dogs shown per level",
                     "poles = their waypoints", "tall pole = survivor"]:
          info.text((tx, ty), line, font=small, fill=(230, 230, 230))
          ty += 32
        writer.append_data(np.asarray(frame))
        if k % 200 == 0:
          el = time.time() - t_walk
          eta = el / max(k, 1) * (steps - k)
          print(f"[rubble] walk test {100 * k / steps:5.1f}%  elapsed {el / 60:4.1f} min  ETA {eta / 60:4.1f} min"
                f"  reached {finished.tolist()}  fell {failed.tolist()}", flush=True)
    writer.close()
    rows = []
    for lv in range(LEVELS):
      ended = finished[lv] + failed[lv] + timed_out[lv]
      rate = finished[lv] / max(ended, 1)
      rows.append(f"  level {lv}: routes ended {ended}, reached survivor {finished[lv]} ({rate:.0%}),"
                  f" fell {failed[lv]}, ran out of time {timed_out[lv]}")
    gate = [finished[lv] / max(finished[lv] + failed[lv] + timed_out[lv], 1) for lv in (0, 1)]
    verdict = "PASS" if min(gate) > 0.5 else "FAIL"
    summary = (f"walk test ({a.seconds:.0f} s, {per_tile * a.variants} dogs per level, given brain):\n"
               + "\n".join(rows)
               + f"\n  gate (levels 0-1 must be > 50% reached): {verdict}")
    print(summary)
    with open(out / "terrain_stats.txt", "a") as f:
      f.write("\n" + summary + "\n")

  print(f"[rubble] done in {time.time() - t0:.0f} s -> {out}")
  env.close()


if __name__ == "__main__":
  main()
