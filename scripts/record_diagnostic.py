"""Diagnostic video: how does a brain fail on the hard rubble levels?

Three columns = levels 2, 3, 4. Top row: wide view of one tile with 3 dogs and
their remaining waypoints (poles; tall pole = survivor). Bottom row: a close
camera that follows one of those dogs. Whenever a shown dog's round ends, a
label says why (reached / fell over / trunk-head contact / left route / out of
time) for 2 s, and a per-level tally is kept. Terrain: unseen tiles by default.

Not a showcase video (no CCTV styling); it's for judging failure modes.

Skill tiles (Stage 2b v2 brains), e.g. slopes level 4 next to mixed 3 and 4:
  uv run python scripts/record_diagnostic.py --task skillcont --tiles slopes:4,mixed:3,mixed:4 \\
      --checkpoint <model.pt> --out videos/diagnostic/skill_cont.mp4

Usage:
  nice -n 19 uv run python scripts/record_diagnostic.py --checkpoint <model.pt> \\
      --out videos/diagnostic/stage2b_cont_levels234.mp4 --seconds 60
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer import ViewerConfig

sys.path.insert(0, str(Path(__file__).parent))
from record_course import add_geom, label, load_font  # noqa: E402
from rubble_gallery import DOG_COLORS, set_cam, shot  # noqa: E402

from rescue_dog.tasks.route.env_cfg import apply_memory_inputs, rubble_route_terrain_cfg, skill_route_terrain_cfg  # noqa: E402

TASKS = {"rubble": "RescueDog-Route-Rubble-Go1", "skillcont": "RescueDog-Route-SkillCont-Go1",
         "skill": "RescueDog-Route-Skill-Go1"}
LEVELS = 5
SHOW = (2, 3, 4)
REASON = {"fell_over": "FELL OVER", "trunk_contact": "BODY HIT RUBBLE", "off_route": "LEFT ROUTE",
          "out_of_terrain_bounds": "LEFT TILE", "route_time_out": "OUT OF TIME", "time_out": "OUT OF TIME",
          "illegal_contact": "THIGH CONTACT", "stuck": "STUCK (no progress 8 s)"}


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--out", default="videos/diagnostic/levels234.mp4")
  p.add_argument("--seconds", type=float, default=60.0)
  p.add_argument("--terrain-seed", type=int, default=2027)
  p.add_argument("--variants", type=int, default=1, help="1 = only the filmed tiles exist (faster render)")
  p.add_argument("--dogs-per-tile", type=int, default=3)
  p.add_argument("--task", choices=list(TASKS), default="rubble")
  p.add_argument("--tiles", default=None,
                 help="skill tasks: three skill:level tiles, e.g. slopes:4,mixed:3,mixed:4")
  p.add_argument("--caption", default="Final Stage 2b brain on unseen rubble")
  p.add_argument("--memory", action="store_true", help="Run 8 brain inputs (history + stuck timer)")
  p.add_argument("--stage3", action="store_true", help="Stage 3 brain inputs (0.3 s memory)")
  p.add_argument("--wet", type=float, default=None,
                 help="Stage 3 slippery ground at this fixed level 0-1 (grip per round + wet patches)")
  p.add_argument("--max-frames", type=int, default=0, help="stop early (timing test)")
  return p.parse_args()


def main():
  a = parse_args()
  t0 = time.time()
  out = Path(a.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  pw, ph = 640, 360
  per = a.dogs_per_tile
  TASK = TASKS[a.task]
  cfg = load_env_cfg(TASK, play=True)
  if a.memory:
    apply_memory_inputs(cfg)
  if a.stage3:
    from rescue_dog.tasks.route.env_cfg import apply_stage3_inputs
    apply_stage3_inputs(cfg)
  if a.wet is not None:
    from rescue_dog.tasks.route.env_cfg import apply_slippery
    apply_slippery(cfg, start_level=a.wet, adaptive=False)
  if a.tiles:  # (name, level, column) per shown tile
    pairs = [(t.split(":")[0], int(t.split(":")[1])) for t in a.tiles.split(",")]
    skills = tuple(dict.fromkeys(sk for sk, _ in pairs))
    tiles = [(f"{sk} level {lv}", lv, skills.index(sk)) for sk, lv in pairs]
    cfg.scene.terrain.terrain_generator = skill_route_terrain_cfg(columns=skills, seed=a.terrain_seed)
  else:
    tiles = [(f"Level {lv}", lv, 0) for lv in SHOW]
    cfg.scene.terrain.terrain_generator = rubble_route_terrain_cfg(num_cols=a.variants, seed=a.terrain_seed)
  cfg.curriculum = {}
  # only the shown tiles get dogs
  n = len(tiles) * per
  cfg.scene.num_envs = n
  cfg.commands["route"].debug_vis = False
  cfg.viewer = ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, width=pw, height=ph,
                            max_extra_envs=0, site_group=(0, 0, 0, 0, 0, 0))
  dev = "cuda:0"
  base = ManagerBasedRlEnv(cfg=cfg, device=dev, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(base)
  ter = base.scene.terrain
  ter.terrain_levels[:] = torch.tensor([tiles[i // per][1] for i in range(n)], device=dev)
  ter.terrain_types[:] = torch.tensor([tiles[i // per][2] for i in range(n)], device=dev)
  base.scene.env_origins[:] = ter.terrain_origins[ter.terrain_levels, ter.terrain_types]
  env.reset()
  lv_of = np.array([i // per for i in range(n)])  # tile index of each dog

  agent = load_rl_cfg(TASK)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device=dev)
  runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  route = base.command_manager.get_term("route")
  tm = base.termination_manager
  robot = base.scene["robot"]
  renderer = base._offline_renderer
  shadow = renderer.renderer.scene.flags
  shadow[mujoco.mjtRndFlag.mjRND_SHADOW] = 0  # shadow-map speckles on rubble (see log)
  origins = ter.terrain_origins.cpu().numpy()
  font, small = load_font(22), load_font(18)

  fps, every = 12.5, 4
  steps = int(a.seconds / base.step_dt)
  total_frames = steps // every
  tally = {c: {} for c in range(len(tiles))}
  flash: dict[int, tuple[str, int]] = {}  # env -> (text, frames left)
  arrived = torch.zeros(n, dtype=torch.bool, device=dev)
  writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=8,
                              ffmpeg_params=["-preset", "veryfast"])
  obs = env.get_observations()
  frames = 0
  with torch.no_grad():
    for k in range(steps):
      obs, _, dones, _ = env.step(policy(obs))
      new = (route.time_at_goal > 0) & (route.time_at_goal <= base.step_dt + 1e-6) & ~arrived
      for i in torch.nonzero(new).flatten().tolist():
        tally[lv_of[i]]["reached"] = tally[lv_of[i]].get("reached", 0) + 1
        flash[i] = ("REACHED SURVIVOR", int(2 * fps))
      arrived |= new
      d = dones.bool()
      if d.any():
        arr = arrived.cpu().numpy()
        why = {name: tm.get_term(name).cpu().numpy() for name in tm.active_terms}
        for i in torch.nonzero(d).flatten().tolist():
          if arr[i]:
            continue
          names = [nm for nm, v in why.items() if v[i] and nm != "rested_at_goal"]
          key = names[0] if names else "time_out"
          tally[lv_of[i]][key] = tally[lv_of[i]].get(key, 0) + 1
          flash[i] = (REASON.get(key, key.upper()), int(2 * fps))
        arrived[d] = False
      if k % every:
        continue

      frame = Image.new("RGB", (pw * len(tiles), ph * 2 + 40), (25, 25, 25))
      wps = route.waypoints_w.cpu().numpy()
      nwp = route.num_waypoints.cpu().numpy()
      cur = route.idx.cpu().numpy()
      pos = robot.data.root_link_pos_w.cpu().numpy()
      for c, (name, lv, col) in enumerate(tiles):
        ids = [c * per + j for j in range(per)]

        def deco(scene, ids=ids):
          for m, i in enumerate(ids):
            col = DOG_COLORS[m % len(DOG_COLORS)]
            for j in range(cur[i], nwp[i]):
              final = j == nwp[i] - 1
              hgt = 0.8 if final else 0.25
              add_geom(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, wps[i, j] + [0, 0, hgt / 2 + 0.3],
                       [0.06 if final else 0.04, hgt / 2, 0], col)
            add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, pos[i] + [0, 0, 0.35], [0.06, 0, 0], col)

        centre = pos[ids].mean(0)
        set_cam(renderer, [centre[0], centre[1], origins[lv, col, 2] - 0.3], 9.0, -38.0, 225.0)
        wide = shot(renderer, base.sim.data, ids, deco).convert("RGB")
        dw = ImageDraw.Draw(wide)
        label(dw, (12, 10), name, font, "lt")
        t = tally[c]
        fails = sum(v for kk, v in t.items() if kk != "reached")
        label(dw, (pw - 12, 10), f"reached {t.get('reached', 0)}  failed {fails}", small, "rt")
        # close camera on the first dog of this level
        f0 = ids[0]
        set_cam(renderer, pos[f0] + [0, 0, -0.05], 3.2, -22.0, 200.0)
        close = shot(renderer, base.sim.data, [f0], deco).convert("RGB")
        dc = ImageDraw.Draw(close)
        label(dc, (12, 10), f"{name}: following the red dog", small, "lt")
        y = 46
        for i in ids:
          if i in flash:
            txt, left = flash[i]
            m = ids.index(i)
            label(dw, (12, y), f"{['red', 'blue', 'yellow', 'green'][m]} dog: {txt}", small, "lt")
            if i == f0:
              label(dc, (pw // 2, ph - 40), txt, font, "mt")
            y += 28
        frame.paste(wide, (c * pw, 0))
        frame.paste(close, (c * pw, ph))
      for i in list(flash):
        txt, left = flash[i]
        flash[i] = (txt, left - 1)
        if left <= 1:
          del flash[i]
      foot = ImageDraw.Draw(frame)
      foot.text((14, ph * 2 + 9), f"{a.caption}   time {k * base.step_dt:5.1f} s   "
                "poles = remaining waypoints, tall pole = survivor   (each dog is its own world: no dog-dog collisions)",
                font=small, fill=(220, 220, 220))
      writer.append_data(np.asarray(frame))
      frames += 1
      if frames % 50 == 0 or frames == 1:
        el = time.time() - t0
        rate = (time.time() - t_loop) / frames if frames > 1 else 0
        print(f"[diag] {100 * frames / total_frames:5.1f}%  frame {frames}/{total_frames}  "
              f"elapsed {el / 60:4.1f} min  ETA {rate * (total_frames - frames) / 60:4.1f} min", flush=True)
      if frames == 1:
        t_loop = time.time()
      if a.max_frames and frames >= a.max_frames:
        break
  writer.close()
  print("tally per level (rounds ended):")
  for c, (name, _, _) in enumerate(tiles):
    print(f"  {name}: {tally[c]}")
  print(f"[diag] done in {time.time() - t0:.0f} s -> {out}")
  env.close()


if __name__ == "__main__":
  main()
