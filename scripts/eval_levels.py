"""Evaluate a route-following brain on every rubble level and write a CSV.

Each dog is fixed to one tile (no curriculum), runs routes back to back for
--seconds, and every round that ends is counted as: reached the survivor,
failed (fell / trunk or leg contact / left the route) or ran out of time.

  --terrain seen    the exact tiles the Stage 2b run trained on (training uses
                    env seed 42, which fixes the terrain seed)
  --terrain unseen  freshly generated tiles the dog has never walked on
                    (generalisation / overfitting test)
  --stochastic      sample actions with the training noise (default: the
                    brain's best guess, no noise)

  --task skill      the Stage 2b v2 skill-curriculum task: results per skill
                    (rough / slopes / steps / objects / mixed) x level
  --task skillcont  the same, for the brain continued from Stage 2b (no memory inputs)

Usage:
  uv run python scripts/eval_levels.py --checkpoint <model.pt> --terrain unseen \\
      --csv docs/results/stage2b_eval.csv --label stage2b
  uv run python scripts/eval_levels.py --task skill --checkpoint <model.pt> \\
      --terrain unseen --csv docs/results/skill_eval.csv --label skill_v2
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from rescue_dog.tasks.route.env_cfg import (
  apply_memory_inputs,
  RUBBLE_VARIANTS,
  SKILL_COLUMNS,
  rubble_route_terrain_cfg,
  skill_route_terrain_cfg,
)

TASKS = {"rubble": "RescueDog-Route-Rubble-Go1", "skill": "RescueDog-Route-Skill-Go1",
         "skillcont": "RescueDog-Route-SkillCont-Go1"}
LEVELS = 5
TRAIN_ENV_SEED = 42
UNSEEN_TERRAIN_SEED = 2027


def training_terrain_seed(env_seed: int = TRAIN_ENV_SEED) -> int:
  """mjlab seeds numpy with the env seed, then the terrain generator draws
  its seed with np.random.randint(0, 10000)."""
  np.random.seed(env_seed)
  return int(np.random.randint(0, 10000))


def parse_args():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--task", choices=list(TASKS), default="rubble")
  p.add_argument("--terrain", choices=["seen", "unseen"], default="seen")
  p.add_argument("--memory", action="store_true", help="Run 8 brain inputs (history + stuck timer)")
  p.add_argument("--stage3", action="store_true", help="Stage 3 brain inputs (0.3 s memory)")
  p.add_argument("--wet", type=float, default=None,
                 help="Stage 3 slippery ground at this fixed level 0-1 (grip per round + wet patches)")
  p.add_argument("--stochastic", action="store_true")
  p.add_argument("--terrain-seed", type=int, default=None, help="override the unseen terrain seed")
  p.add_argument("--dogs-per-tile", type=int, default=6)
  p.add_argument("--seconds", type=float, default=90.0)
  p.add_argument("--friction", type=float, default=None,
                 help="fix every dog's foot friction (default: random 0.3-1.5 per dog, as in training)")
  p.add_argument("--label", default="")
  p.add_argument("--csv", default=None, help="append results to this CSV")
  return p.parse_args()


def main():
  a = parse_args()
  t0 = time.time()
  if a.terrain == "seen":
    seed = training_terrain_seed()
  else:
    seed = a.terrain_seed if a.terrain_seed is not None else UNSEEN_TERRAIN_SEED
  TASK = TASKS[a.task]
  cfg = load_env_cfg(TASK, play=True)  # no pushes, no observation noise
  if a.memory:
    apply_memory_inputs(cfg)
  if a.stage3:
    from rescue_dog.tasks.route.env_cfg import apply_stage3_inputs
    apply_stage3_inputs(cfg)
  if a.wet is not None:
    from rescue_dog.tasks.route.env_cfg import apply_slippery
    apply_slippery(cfg, start_level=a.wet, adaptive=False)
  if a.friction is not None:
    cfg.events["foot_friction_slide"].params["ranges"] = (a.friction, a.friction)
  skill = a.task in ("skill", "skillcont")
  if skill:
    columns = SKILL_COLUMNS
    cfg.scene.terrain.terrain_generator = skill_route_terrain_cfg(seed=seed)
  else:
    columns = ("mixed",) * RUBBLE_VARIANTS
    cfg.scene.terrain.terrain_generator = rubble_route_terrain_cfg(num_cols=RUBBLE_VARIANTS, seed=seed)
  NCOL = len(columns)
  types = sorted(set(columns), key=columns.index)
  cfg.curriculum = {}
  per_tile = a.dogs_per_tile
  n = LEVELS * NCOL * per_tile
  cfg.scene.num_envs = n
  cfg.commands["route"].debug_vis = False
  dev = "cuda:0"
  base = ManagerBasedRlEnv(cfg=cfg, device=dev)
  env = RslRlVecEnvWrapper(base)
  ter = base.scene.terrain
  tile = torch.arange(n, device=dev) // per_tile
  ter.terrain_levels[:] = tile // NCOL
  ter.terrain_types[:] = tile % NCOL
  base.scene.env_origins[:] = ter.terrain_origins[ter.terrain_levels, ter.terrain_types]
  env.reset()

  agent = load_rl_cfg(TASK)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device=dev)
  runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  route = base.command_manager.get_term("route")
  tm = base.termination_manager

  col_type = np.array([types.index(c) for c in columns])
  tile_np = tile.cpu().numpy()
  lv_of = col_type[tile_np % NCOL] * LEVELS + tile_np // NCOL  # group = (skill, level)
  G = len(types) * LEVELS
  reached = np.zeros(G, int)
  failed = np.zeros(G, int)
  timed_out = np.zeros(G, int)
  times: list[list[float]] = [[] for _ in range(G)]
  speeds: list[list[float]] = [[] for _ in range(G)]
  arrived = torch.zeros(n, dtype=torch.bool, device=dev)
  steps = int(a.seconds / base.step_dt)
  obs = env.get_observations()
  with torch.no_grad():
    for k in range(steps):
      length = route.route_length.clone()
      t_ep = base.episode_length_buf.float() * base.step_dt
      act = policy(obs, stochastic_output=True) if a.stochastic else policy(obs)
      obs, _, dones, _ = env.step(act)
      new = (route.time_at_goal > 0) & (route.time_at_goal <= base.step_dt + 1e-6) & ~arrived
      for i in torch.nonzero(new).flatten().tolist():
        lv = lv_of[i]
        reached[lv] += 1
        times[lv].append(float(t_ep[i]))
        speeds[lv].append(float(length[i] / max(float(t_ep[i]), 1e-3)))
      arrived |= new
      d = dones.bool()
      if d.any():
        term = tm.terminated.cpu().numpy()
        arr = arrived.cpu().numpy()
        for i in torch.nonzero(d).flatten().tolist():
          if not arr[i]:
            (failed if term[i] else timed_out)[lv_of[i]] += 1
        arrived[d] = False

  mode = "with noise" if a.stochastic else "no noise"
  if a.friction is not None:
    mode += f", friction {a.friction}"
  if a.wet is not None:
    mode += f", wet level {a.wet}"
  print(f"\n{a.label}  task={a.task}  terrain={a.terrain} (seed {seed})  {mode}  "
        f"{per_tile} dogs per tile, {a.seconds:.0f} s")
  print(("skill   " if skill else "") +
        "level | rounds | reached survivor | failed | out of time | median time | median speed")
  rows = []
  for gi in range(G):
    lv, sk = gi % LEVELS, types[gi // LEVELS]
    ended = reached[gi] + failed[gi] + timed_out[gi]
    r = dict(label=a.label, checkpoint=a.checkpoint, terrain=a.terrain, terrain_seed=seed,
             mode=mode, skill=sk, level=lv, rounds=int(ended),
             success=round(reached[gi] / max(ended, 1), 3),
             fail=round(failed[gi] / max(ended, 1), 3),
             timeout=round(timed_out[gi] / max(ended, 1), 3),
             median_time_s=round(float(np.median(times[gi])), 2) if times[gi] else "",
             median_speed_mps=round(float(np.median(speeds[gi])), 2) if speeds[gi] else "")
    if not skill:
      r.pop("skill")
    rows.append(r)
    prefix = f"{sk:8s} " if skill else "  "
    print(f"{prefix}{lv}   | {ended:6d} | {r['success']:16.0%} | {r['fail']:6.0%} | {r['timeout']:11.0%}"
          f" | {r['median_time_s']!s:>11} | {r['median_speed_mps']!s:>12}")
  if a.csv:
    path = Path(a.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
      w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
      if new_file:
        w.writeheader()
      w.writerows(rows)
  print(f"done in {time.time() - t0:.0f} s")
  env.close()


if __name__ == "__main__":
  main()
