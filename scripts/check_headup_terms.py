"""Run 9 pre-check: do the new "keep your head up" penalties warn *before*
body hits, and how often do they fire in normal walking? No training: a
trained brain walks the exam tiles (unseen mixed rubble, levels 3 and 4) and
every step we compute, for each dog:
  gap    = head underside -> highest ground/piece under or just ahead (m)
  pitch  = nose-down pitch beyond the descent angle (deg)
  height = trunk above the heightfield ground (m)
and the three penalties (head_clearance, nose_dive, low_body) with Run 9's
weights. When a round ends with a body hit we look back 1 s.

  uv run python scripts/check_headup_terms.py --checkpoint <model.pt> --memory
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from rescue_dog.tasks.route import mdp
from rescue_dog.tasks.route.env_cfg import RUBBLE_VARIANTS, rubble_route_terrain_cfg
from rescue_dog.tasks.route.mdp.rewards import _pitch_down, _ROBOT, _slope_down

TASK = "RescueDog-Route-HeadUp-Go1"
BACK = 50  # steps (1 s) of look-back before a body hit


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--terrain-seed", type=int, default=2027)
  p.add_argument("--dogs-per-tile", type=int, default=4)
  p.add_argument("--seconds", type=float, default=60.0)
  p.add_argument("--levels", default="3,4")
  a = p.parse_args()

  levels = [int(x) for x in a.levels.split(",")]
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.terrain.terrain_generator = rubble_route_terrain_cfg(num_cols=RUBBLE_VARIANTS, seed=a.terrain_seed)
  cfg.curriculum = {}
  per, NCOL = a.dogs_per_tile, RUBBLE_VARIANTS
  n = len(levels) * NCOL * per
  cfg.scene.num_envs = n
  cfg.commands["route"].debug_vis = False
  W = {k: cfg.rewards[k].weight for k in ("head_clearance", "nose_dive", "low_body")}
  P = {k: cfg.rewards[k].params for k in W}
  dev = "cuda:0"
  base = ManagerBasedRlEnv(cfg=cfg, device=dev)
  env = RslRlVecEnvWrapper(base)
  ter = base.scene.terrain
  tile = torch.arange(n, device=dev) // per
  ter.terrain_levels[:] = torch.tensor(levels, device=dev)[tile // NCOL]
  ter.terrain_types[:] = tile % NCOL
  base.scene.env_origins[:] = ter.terrain_origins[ter.terrain_levels, ter.terrain_types]
  env.reset()
  runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(TASK)), device=dev)
  runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  route = base.command_manager.get_term("route")
  tm = base.termination_manager

  ring = torch.zeros(BACK, n, 3, device=dev)  # gap, pitch excess (deg), height
  pen_ring = torch.zeros(BACK, n, 3, device=dev)
  age = torch.zeros(n, dtype=torch.long, device=dev)  # steps since reset
  all_vals, all_pens = [], []
  hits = []  # per body hit: [BACK, 3] values, [BACK, 3] penalties, valid steps
  other_end = 0
  obs = env.get_observations()
  steps = int(a.seconds / base.step_dt)
  with torch.no_grad():
    for k in range(steps):
      gap = mdp.head_clearance_raw(base)
      pex = torch.rad2deg(_pitch_down(base, _ROBOT) - _slope_down(base, "route", _ROBOT).clamp(min=0.0))
      h = mdp.body_height_raw(base)
      pens = torch.stack([mdp.head_clearance(base, **P["head_clearance"]),
                          mdp.nose_dive(base, **P["nose_dive"]),
                          mdp.low_body(base, **P["low_body"])], -1)
      vals = torch.stack([gap, pex, h], -1)
      ring = torch.roll(ring, -1, 0); ring[-1] = vals
      pen_ring = torch.roll(pen_ring, -1, 0); pen_ring[-1] = pens
      moving = ~route.finished
      if k % 5 == 0:
        all_vals.append(vals[moving].cpu()); all_pens.append(pens[moving].cpu())
      obs, _, dones, _ = env.step(policy(obs))
      age += 1
      d = dones.bool()
      if d.any():
        hit = tm.get_term("trunk_contact") & d
        for i in torch.nonzero(hit).flatten().tolist():
          valid = int(min(age[i].item() - 1, BACK))
          if valid >= 10:
            hits.append((ring[:, i].cpu(), pen_ring[:, i].cpu(), valid))
        other_end += int((d & ~hit).sum())
        age[d] = 0

  V = torch.cat(all_vals).numpy(); PN = torch.cat(all_pens).numpy()
  names = ("head gap (m)", "nose-down beyond slope (deg)", "trunk height (m)")
  pn = ("head_clearance", "nose_dive", "low_body")
  print(f"\n=== Run 9 penalty check: {a.checkpoint.split('/')[-1]}, levels {levels}, "
        f"{n} dogs, {a.seconds:.0f} s ===")
  print("Normal walking (all moving dogs, every 5th step):")
  for j, nm in enumerate(names):
    q = np.percentile(V[:, j], [5, 25, 50, 75, 95])
    print(f"  {nm:30s} p5 {q[0]:6.2f}  p25 {q[1]:6.2f}  median {q[2]:6.2f}  p75 {q[3]:6.2f}  p95 {q[4]:6.2f}")
  tot = 0.0
  for j, nm in enumerate(pn):
    on = (PN[:, j] > 0).mean() * 100
    cost = -W[nm] * PN[:, j].mean()
    tot += cost
    print(f"  {nm:15s} active {on:5.1f}% of the time, average cost {cost:.3f}/s (weight {W[nm]})")
  print(f"  all three: {tot:.3f}/s  (for scale: progress pays ~3/s at 1 m/s, a body hit costs 20)")
  print(f"\nBody hits: {len(hits)} (other round endings: {other_end})")
  if hits:
    for j, nm in enumerate(pn):
      for win, lab in ((10, "0.2 s"), (25, "0.5 s"), (50, "1.0 s")):
        fired = [float(pr[-min(win, v):, j].max()) > 0 for _, pr, v in hits]
        strong = [float(pr[-min(win, v):, j].max()) >= 0.5 for _, pr, v in hits]
        print(f"  {nm:15s} active in the last {lab}: {np.mean(fired) * 100:5.1f}% of hits "
              f"(>= half strength: {np.mean(strong) * 100:5.1f}%)")
    any_fired = [float(pr[-25:].max()) > 0 for _, pr, v in hits]
    print(f"  any of the three in the last 0.5 s: {np.mean(any_fired) * 100:.1f}% of hits")
    # lead time: how long before the hit the head warning first went on (continuously)
    leads = []
    for _, pr, v in hits:
      on = (pr[-v:, 0] > 0).numpy()[::-1]
      leads.append(int(np.argmin(on)) if not on.all() else v)
    leads = np.array(leads) * base.step_dt
    print(f"  head warning on continuously before the hit: median {np.median(leads):.2f} s, "
          f"p75 {np.percentile(leads, 75):.2f} s")
    for j, nm in enumerate(names):
      at = np.array([float(vr[-1, j]) for vr, _, _ in hits])
      ago = np.array([float(vr[-min(25, v), j]) for vr, _, v in hits])
      print(f"  {nm:30s} at the hit median {np.median(at):6.2f}, 0.5 s before {np.median(ago):6.2f}")


if __name__ == "__main__":
  main()
