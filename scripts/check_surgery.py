"""Check the Run 8 "network surgery" warm start (runner.SurgeryRunner).

Loads an old brain (Run 7 layout) into the Run 8 task, whose actor has extra
inputs (body-reading history + stuck timer). The expanded brain must act
exactly like the old one: same actions for the same situation. We feed the
old brain only the columns it knows (newest frame of each term) and compare.
Then a few steps are simulated to check it also holds as the history fills.

  uv run python scripts/check_surgery.py --checkpoint <run7 model.pt>
  uv run python scripts/check_surgery.py --task RescueDog-Route-Slippery-Go1 --checkpoint <run9 model.pt>
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import torch
from torch import nn

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from rsl_rl.modules.normalization import EmpiricalNormalization

from rescue_dog.tasks.route.runner import Stage3Runner, SurgeryRunner

RUNNERS = {"RescueDog-Route-Memory-Go1": SurgeryRunner,  # Run 7 brain -> Run 8 inputs
           "RescueDog-Route-Slippery-Go1": Stage3Runner}  # Run 9 brain -> Stage 3 inputs


def old_actor(sd: dict, dev: str):
  """Old brain from its state dict: normaliser + MLP (same layer sizes)."""
  w = sd["mlp.0.weight"].shape[1]
  norm = EmpiricalNormalization(w).to(dev)
  norm.load_state_dict({k.removeprefix("obs_normalizer."): v for k, v in sd.items() if k.startswith("obs_normalizer.")})
  norm.eval()
  mlp = nn.Sequential(nn.Linear(w, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                      nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12)).to(dev)
  mlp.load_state_dict({k.removeprefix("mlp."): v for k, v in sd.items() if k.startswith("mlp.")})
  return lambda x: mlp(norm(x))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--steps", type=int, default=100)
  p.add_argument("--task", choices=list(RUNNERS), default="RescueDog-Route-Memory-Go1")
  a = p.parse_args()
  TASK = a.task
  dev = "cuda:0"
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 64
  base = ManagerBasedRlEnv(cfg=cfg, device=dev)
  env = RslRlVecEnvWrapper(base)
  runner = RUNNERS[TASK](env, asdict(load_rl_cfg(TASK)), device=dev)
  runner.load(a.checkpoint, map_location=dev)
  new = runner.alg._raw_actor
  new.eval()
  old_sd = torch.load(a.checkpoint, map_location=dev, weights_only=False)["actor_state_dict"]
  old = old_actor(old_sd, dev)
  new_cols, old_cols, fresh = runner._column_map("actor", old_sd["mlp.0.weight"].shape[1])
  order = torch.tensor(new_cols, device=dev)[torch.argsort(torch.tensor(old_cols, device=dev))]
  print(f"actor inputs: old {len(old_cols)}, new {new.obs_dim}, brand-new term columns {len(fresh)}")

  worst = 0.0
  obs = env.get_observations()
  with torch.no_grad():
    for k in range(a.steps):
      x = obs["actor"]
      a_new = new.mlp(new.obs_normalizer(x))
      a_old = old(x[:, order])
      worst = max(worst, (a_new - a_old).abs().max().item())
      obs, _, _, _ = env.step(a_new)
  print(f"largest action difference over {a.steps} steps x {cfg.scene.num_envs} dogs: {worst:.2e} "
        f"({'PASS' if worst < 1e-4 else 'FAIL'})")
  if fresh:
    print(f"brand-new input range seen: max {obs['actor'][:, fresh].max().item():.3f}")


if __name__ == "__main__":
  main()
