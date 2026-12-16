"""Stage 3a pre-check: do the wet patches and per-round grip really reach the
feet, and what do they cost in speed? Loads a Run 9 brain into the Slippery
task (Stage3Runner surgery), walks dogs on level 3-4 tiles at a fixed
slippery level, and reports what the feet felt.

  uv run python scripts/check_slippery.py --checkpoint <run9 model.pt> --level 1.0
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from rescue_dog.tasks.route.runner import Stage3Runner

TASK = "RescueDog-Route-Slippery-Go1"


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--level", type=float, default=1.0)
  p.add_argument("--envs", type=int, default=256)
  p.add_argument("--steps", type=int, default=1000)
  a = p.parse_args()
  dev = "cuda:0"
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = a.envs
  cfg.commands["route"].debug_vis = False
  for k in ("slippery_reset", "wet_patches"):
    cfg.events[k].params["start_level"] = a.level
  base = ManagerBasedRlEnv(cfg=cfg, device=dev)
  env = RslRlVecEnvWrapper(base)
  ter = base.scene.terrain
  ter.terrain_levels[:] = torch.randint(4, 7, (a.envs,), device=dev)  # rows 3, 3.5, 4
  base.scene.env_origins[:] = ter.terrain_origins[ter.terrain_levels, ter.terrain_types]
  env.reset()
  runner = Stage3Runner(env, asdict(load_rl_cfg(TASK)), device=dev)
  runner.load(a.checkpoint, load_cfg={"actor": True}, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  st = base._rd_slip  # type: ignore[attr-defined]
  print(f"slippery level {st['level']}")
  grips, wet_frac, payloads = [], [], []
  obs = env.get_observations()
  torch.cuda.synchronize(); t0 = time.time()
  with torch.no_grad():
    for k in range(a.steps):
      obs, _, _, _ = env.step(policy(obs))
      if k % 10 == 0:
        f = base.sim.model.geom_friction[:, st["foot_ids"], 0]
        grips.append(f.flatten().cpu())
        wet_frac.append(st["on_wet"].float().mean().item())
        payloads.append(obs["critic"][:, -1].cpu())
  torch.cuda.synchronize(); dt = time.time() - t0
  g = torch.cat(grips)
  q = torch.quantile(g, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]))
  print(f"foot grip seen: p5 {q[0]:.2f}  p25 {q[1]:.2f}  median {q[2]:.2f}  p75 {q[3]:.2f}  p95 {q[4]:.2f}"
        f"  (min {g.min():.2f}, max {g.max():.2f})")
  print(f"round grip per dog now: min {st['round_grip'].min():.2f}, mean {st['round_grip'].mean():.2f}, "
        f"max {st['round_grip'].max():.2f}; patch grip mean {st['patch_grip'].mean():.2f}")
  print(f"feet standing on wet patches: {100 * sum(wet_frac) / len(wet_frac):.1f}% of foot-steps")
  same = (st["on_wet"] != st["on_wet"][:, :1]).any(-1).float().mean().item()
  print(f"dogs with some feet wet and some dry right now: {100 * same:.0f}%")
  pl = torch.cat(payloads)
  print(f"critic payload input: min {pl.min():.2f}, max {pl.max():.2f} kg")
  print(f"speed: {a.steps * a.envs / dt:.0f} env-steps/s with {a.envs} dogs ({dt:.1f} s for {a.steps} steps)")


if __name__ == "__main__":
  main()
