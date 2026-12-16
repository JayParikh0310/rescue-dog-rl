"""Stage 3a: slippery ground (design: docs/design_stage3.md).

Two layers of grip, both on the feet (the Go1's foot geoms have contact
priority, so the foot's friction is the friction of every foot contact):
  - round grip: drawn for each dog at every reset, leaning slippery
    (half the draws in [low, 0.6], half in [0.6, 1.2]);
  - wet patches: round "wet" areas on each tile (fixed layout per tile). A
    foot standing inside an active patch gets the patch grip (lower) instead.
    Applied every control step, per foot.
One number, the slippery level s (0..1), sets how hard this is: the low end
of the round grip (0.4 -> 0.2), how many patches are active (25% -> 75%)
and the patch grip (0.30-0.40 -> 0.15-0.25). A curriculum term raises s while
the dogs keep reaching high rubble levels and lowers it when they don't.

The actor is never told the grip: it has to feel slips through its body
memory. The critic gets each foot's true grip (privileged information).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
FOOT_GEOMS = ("FR_foot_collision", "FL_foot_collision", "RR_foot_collision", "RL_foot_collision")


def _grip_low(s: float) -> float:
  return 0.4 - 0.2 * s


def _patch_share(s: float) -> float:
  return 0.25 + 0.5 * s


def _patch_grip_range(s: float) -> tuple[float, float]:
  return 0.30 - 0.15 * s, 0.40 - 0.15 * s


def _state(env: ManagerBasedRlEnv, start_level: float = 0.0, patches_per_tile: int = 12,
           radius: tuple[float, float] = (0.5, 1.8), seed: int = 1234) -> dict:
  st = getattr(env, "_rd_slip", None)
  if st is not None:
    return st
  dev = env.device
  asset = env.scene[_ROBOT.name]
  local, _ = asset.find_geoms(FOOT_GEOMS, preserve_order=True)
  ter = env.scene.terrain
  assert ter is not None and ter.terrain_origins is not None
  rows, cols = ter.terrain_origins.shape[:2]
  half = float(ter.cfg.terrain_generator.size[0]) / 2 - 0.5  # type: ignore[union-attr]
  g = torch.Generator(device="cpu").manual_seed(seed)
  T, K = rows * cols, patches_per_tile
  centres = (torch.rand(T, K, 2, generator=g) * 2 - 1) * half
  # keep the spawn spot (tile centre) dry
  near = torch.norm(centres, dim=-1) < 1.0
  centres[near] = centres[near] / torch.norm(centres[near], dim=-1, keepdim=True).clamp(min=1e-6) * 1.0
  radii = radius[0] + torch.rand(T, K, generator=g) * (radius[1] - radius[0])
  thresholds = torch.rand(T, K, generator=g)
  n = env.num_envs
  st = {
    "foot_local": torch.tensor(local, device=dev),
    "foot_ids": asset.indexing.geom_ids[torch.tensor(local, device=dev)].long(),
    "cols": cols,
    "centres": centres.to(dev), "radii": radii.to(dev), "thresholds": thresholds.to(dev),
    "level": float(start_level),
    "round_grip": torch.ones(n, device=dev),
    "patch_grip": torch.full((n,), 0.35, device=dev),
    "on_wet": torch.zeros(n, len(local), dtype=torch.bool, device=dev),
    "last_check": None, "start": None,
  }
  env._rd_slip = st  # type: ignore[attr-defined]
  return st


def slippery_reset(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, start_level: float = 0.0) -> None:
  """Reset event: new round grip and patch grip for the resetting dogs."""
  st = _state(env, start_level=start_level)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  k = len(env_ids)
  if k == 0:
    return
  s = st["level"]
  lo = _grip_low(s)
  u = torch.rand(k, device=env.device)
  slippery_half = torch.rand(k, device=env.device) < 0.5
  grip = torch.where(slippery_half, lo + u * (0.6 - lo), 0.6 + u * 0.6)
  plo, phi = _patch_grip_range(s)
  patch = plo + torch.rand(k, device=env.device) * (phi - plo)
  st["round_grip"][env_ids] = grip
  st["patch_grip"][env_ids] = torch.minimum(patch, grip)


@requires_model_fields("geom_friction")
def wet_patch_friction(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                       start_level: float = 0.0) -> None:
  """Step event: each foot gets the patch grip if it stands in an active wet
  patch of its dog's tile, else the round grip."""
  st = _state(env, start_level=start_level)
  ter = env.scene.terrain
  asset = env.scene[_ROBOT.name]
  feet = asset.data.geom_pos_w[:, st["foot_local"], :2]  # [B, 4, 2]
  tile = ter.terrain_levels * st["cols"] + ter.terrain_types  # type: ignore[union-attr]
  local = feet - env.scene.env_origins[:, None, :2]
  c, r, th = st["centres"][tile], st["radii"][tile], st["thresholds"][tile]  # [B,K,2], [B,K]
  active = th < _patch_share(st["level"])
  inside = torch.norm(local[:, :, None, :] - c[:, None], dim=-1) < r[:, None]  # [B,4,K]
  wet = (inside & active[:, None]).any(-1)
  st["on_wet"] = wet
  grip = torch.where(wet, st["patch_grip"][:, None], st["round_grip"][:, None])
  env.sim.model.geom_friction[:, st["foot_ids"], 0] = grip


def slippery_level(env: ManagerBasedRlEnv, env_ids: torch.Tensor, start_level: float = 0.0,
                   up_row: float = 4.5, down_row: float = 3.5, step: float = 0.1,
                   every_iterations: int = 100, steps_per_iteration: int = 24) -> dict[str, torch.Tensor]:
  """Curriculum: every `every_iterations`, raise the slippery level by `step`
  if the dogs' mean terrain row is >= up_row, lower it if < down_row."""
  st = _state(env, start_level=start_level)
  now = env.common_step_counter
  if st["last_check"] is None or now < st["last_check"] or now - st["last_check"] > 10 * every_iterations * steps_per_iteration:
    st["last_check"] = now  # first call, or a resume jumped the step counter
  elif now - st["last_check"] >= every_iterations * steps_per_iteration:
    st["last_check"] = now
    row = float(env.scene.terrain.terrain_levels.float().mean())  # type: ignore[union-attr]
    if row >= up_row:
      st["level"] = min(1.0, st["level"] + step)
    elif row < down_row:
      st["level"] = max(0.0, st["level"] - step)
  dev = env.device
  return {"level": torch.tensor(st["level"], device=dev),
          "round_grip_mean": st["round_grip"].mean(),
          "feet_on_wet": st["on_wet"].float().mean()}


def foot_friction(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Critic input: each foot's current grip [B, 4]."""
  st = _state(env)
  return env.sim.model.geom_friction[:, st["foot_ids"], 0]


def payload(env: ManagerBasedRlEnv, body_name: str = "trunk") -> torch.Tensor:
  """Critic input: extra mass on the trunk (kg) [B, 1]."""
  asset = env.scene[_ROBOT.name]
  local, _ = asset.find_bodies(body_name)
  bid = asset.indexing.body_ids[local[0]]
  default = float(env.sim.mj_model.body_mass[int(bid)])
  return (env.sim.model.body_mass[:, bid] - default).unsqueeze(-1)
