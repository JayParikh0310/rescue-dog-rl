"""Quick GPU check of the skill-curriculum task before a long run.

Runs the *training* version of the task (noise, pushes, curriculum, hard
starts) with a trained brain for a few dozen iterations' worth of steps and
reports:
  1. hard starts: share of rounds that start mid-route, and how often those
     dogs fall in their first second compared with normal starts (a high
     number means bad spawn poses, e.g. inside rubble);
  2. phase switch: it happens at the (shortened) switch iteration, counted
     from the start of this run even after a resumed step counter, and the
     dogs end up spread over the columns as in PHASE2_SHARE.

  uv run python scripts/check_skill_task.py --checkpoint <model.pt>
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from rescue_dog.tasks.route.env_cfg import PHASE2_SHARE, SKILL_COLUMNS


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--task", default="RescueDog-Route-SkillCont-Go1")
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--num-envs", type=int, default=512)
  p.add_argument("--switch", type=int, default=15, help="phase switch iteration for the test")
  p.add_argument("--iterations", type=int, default=40)
  p.add_argument("--resumed-counter", type=int, default=12546 * 24,
                 help="step counter a resumed checkpoint would restore")
  a = p.parse_args()

  dev = "cuda:0"
  cfg = load_env_cfg(a.task)
  cfg.scene.num_envs = a.num_envs
  cfg.commands["route"].debug_vis = False
  has_phase = "skill_phase" in cfg.curriculum
  if has_phase:
    sp = cfg.curriculum["skill_phase"].params
    sp["switch_iteration"], sp["early_iteration"] = a.switch, 10**9
  base = ManagerBasedRlEnv(cfg=cfg, device=dev)
  env = RslRlVecEnvWrapper(base)
  runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(a.task)), device=dev)
  runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  base.common_step_counter = a.resumed_counter  # what resuming does

  route = base.command_manager.get_term("route")
  tm = base.termination_manager
  ter = base.scene.terrain
  n = a.num_envs
  hard = route.hard_started.clone()
  starts = {True: 0, False: 0}
  early_falls = {True: 0, False: 0}
  mode_starts = [0, 0, 0]  # among hard starts: anywhere, descent, climb
  mode = route.hard_mode.clone()
  mode_falls = [0, 0, 0]
  switch_at = None
  age = torch.zeros(n, device=dev)
  obs = env.get_observations()
  with torch.no_grad():
    for k in range(a.iterations * 24):
      obs, _, dones, _ = env.step(policy(obs))
      d = dones.bool()
      if has_phase and switch_at is None and base._rd_skill_phase["phase"] == 2:
        switch_at = k // 24
      # Early fall: a round that ended by termination (not time-out) less
      # than 1 s after it started; judged with the start type of that round.
      fell = d & tm.terminated & (age < 1.0)
      for flag in (True, False):
        early_falls[flag] += int((fell & (hard == flag)).sum())
      for mm in range(3):
        mode_falls[mm] += int((fell & hard & (mode == mm)).sum())
      # New rounds and how they started.
      if d.any():
        hs = route.hard_started[d]
        starts[True] += int(hs.sum())
        starts[False] += int((~hs).sum())
      hard = torch.where(d, route.hard_started, hard)
      mode = torch.where(d, route.hard_mode, mode)
      if d.any():
        for mm in range(3):
          mode_starts[mm] += int((route.hard_started[d] & (route.hard_mode[d] == mm)).sum())
      age = torch.where(d, torch.zeros_like(age), age + base.step_dt)

  print("\n=== hard starts ===")
  tot = starts[True] + starts[False]
  print(f"rounds started: {tot}, mid-route (hard) starts: {starts[True]} "
        f"({starts[True] / max(tot, 1):.0%}, target = the task's hard_start_prob)")
  for flag, name in ((True, "hard start"), (False, "normal start")):
    print(f"  {name:12s}: fell within 1 s in {early_falls[flag]} of {starts[flag]} rounds "
          f"({early_falls[flag] / max(starts[flag], 1):.1%})")
  names = ["anywhere", "mound top, facing down", "mound foot, facing up"]
  for mm in range(3):
    print(f"    {names[mm]:24s}: {mode_starts[mm]} starts, fell within 1 s: {mode_falls[mm]}")
  if not has_phase:
    lv = ter.terrain_levels.float()
    print(f"\nterrain rows now: mean {float(lv.mean()):.2f}, "
          f"share per row {[round(float((ter.terrain_levels == r).float().mean()), 2) for r in range(int(ter.terrain_origins.shape[0]))]}")
    env.close()
    return
  st = base._rd_skill_phase
  types = st["types"]
  col_type = st["col_type"]
  dog_type = col_type[ter.terrain_types]
  print("\n=== phase switch ===")
  print(f"switch requested at run iteration {a.switch} (step counter started at "
        f"{a.resumed_counter}, i.e. a resumed run); switched at iteration {switch_at}")
  moved = float(st["moved"].float().mean())
  print(f"dogs moved to their phase-2 column so far: {moved:.0%}")
  for kk, t in enumerate(types):
    m = dog_type == kk
    lv = float(ter.terrain_levels[m].float().mean()) if m.any() else float("nan")
    print(f"  {t:8s} share now {float(m.float().mean()):.0%} (phase-2 target {PHASE2_SHARE[t]:.0%}),"
          f" mean level {lv:.2f}")
  assert len(SKILL_COLUMNS) == len(col_type)
  env.close()


if __name__ == "__main__":
  main()
