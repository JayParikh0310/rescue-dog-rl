"""Rubble-level curriculum for routes (Stage 2b onwards)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from .route_command import RouteCommand


def route_terrain_levels(env: ManagerBasedRlEnv, env_ids: torch.Tensor,
                         command_name: str = "route",
                         demote_below: float = 0.5,
                         graduate_min_row: int | None = None) -> dict[str, torch.Tensor]:
  """Promote a dog that finished its whole route; demote one that covered less
  than `demote_below` of it (fell early, got lost, froze). Runs at reset, while
  the command still holds the finished episode's route.

  A dog promoted past the top level goes to a random level (mjlab's rule), so
  dogs that have mastered everything keep practising all levels.
  `graduate_min_row` (Run 9): such a dog instead goes to a random row from
  `graduate_min_row` up to the top, so graduates keep practising hard ground.
  """
  terrain = env.scene.terrain
  assert terrain is not None
  t: RouteCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  done_frac = 1.0 - t.route_left()[env_ids] / t.route_length[env_ids].clamp(min=1e-6)
  move_up = t.finished[env_ids].clone()
  move_down = (done_frac < demote_below) & ~move_up
  if env.common_step_counter == 0:  # first reset: nothing has been walked yet
    move_up[:] = False
    move_down[:] = False
  top = terrain.max_terrain_level - 1
  graduate = move_up & (terrain.terrain_levels[env_ids] == top)
  terrain.update_env_origins(env_ids, move_up, move_down)
  if graduate_min_row is not None and bool(graduate.any()):
    ids = env_ids[graduate]
    terrain.terrain_levels[ids] = torch.randint_like(terrain.terrain_levels[ids], graduate_min_row, top + 1)
    terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]
  levels = terrain.terrain_levels.float()
  out: dict[str, torch.Tensor] = {"mean": levels.mean(), "max": levels.max()}
  n_levels = int(terrain.terrain_origins.shape[0]) if terrain.terrain_origins is not None else 1
  for lv in range(n_levels):
    out[f"share_level_{lv}"] = (terrain.terrain_levels == lv).float().mean()
  return out


def skill_phase(env: ManagerBasedRlEnv, env_ids: torch.Tensor, columns: tuple[str, ...],
                phase2_share: dict[str, float], switch_iteration: int = 4000,
                early_iteration: int = 1500, early_level: float = 3.0,
                steps_per_iteration: int = 24) -> dict[str, torch.Tensor]:
  """Stage 2b v2, two phases (docs/design_skill_curriculum.md).

  Phase 1: dogs stay on the skill column they were spawned on (shares from the
  terrain's `proportion`). Phase 2 starts at `switch_iteration`, or earlier
  (from `early_iteration`) once dogs on the single-skill columns average
  level >= `early_level`. From then on each dog, at its next reset, is moved to
  a column drawn from `phase2_share` (mostly mixed rubble, the rest keeps
  rehearsing the single skills), keeping its level. Must run after
  `route_terrain_levels`.
  """
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  dev = env.device
  st = getattr(env, "_rd_skill_phase", None)
  if st is None:
    types = sorted(set(columns), key=columns.index)
    col_type = torch.tensor([types.index(c) for c in columns], device=dev)
    st = {"types": types, "col_type": col_type, "phase": 1,
          "moved": torch.zeros(env.num_envs, dtype=torch.bool, device=dev), "target": None,
          "start": env.common_step_counter, "last": env.common_step_counter}
    env._rd_skill_phase = st  # type: ignore[attr-defined]
  types, col_type = st["types"], st["col_type"]
  # Iterations count from the start of *this* run. Resuming a checkpoint makes
  # mjlab restore its step counter (a jump of thousands of iterations); such a
  # jump is not training time, so shift the start by it.
  now = env.common_step_counter
  if now < st["last"] or now - st["last"] > 100 * steps_per_iteration:
    st["start"] += now - st["last"]
  st["last"] = now
  levels = terrain.terrain_levels
  dog_type = col_type[terrain.terrain_types]

  if st["phase"] == 1:
    it = (now - st["start"]) // steps_per_iteration
    single = dog_type != types.index("mixed")
    skill_level = levels[single].float().mean() if single.any() else levels.float().mean()
    if it >= switch_iteration or (it >= early_iteration and float(skill_level) >= early_level):
      st["phase"] = 2
      w = torch.tensor([phase2_share[t] for t in types], device=dev)
      new_type = torch.multinomial(w, env.num_envs, replacement=True)
      target = torch.empty(env.num_envs, dtype=torch.long, device=dev)
      for k in range(len(types)):
        cols = torch.nonzero(col_type == k).flatten()
        m = new_type == k
        target[m] = cols[torch.randint(len(cols), (int(m.sum()),), device=dev)]
      st["target"] = target

  if st["phase"] == 2 and len(env_ids) > 0:
    ids = env_ids[~st["moved"][env_ids]]
    if len(ids) > 0:
      terrain.terrain_types[ids] = st["target"][ids]
      env.scene.env_origins[ids] = terrain.terrain_origins[levels[ids], terrain.terrain_types[ids]]
      st["moved"][ids] = True
      dog_type = col_type[terrain.terrain_types]

  out: dict[str, torch.Tensor] = {"phase": torch.tensor(float(st["phase"]), device=dev),
                                  "run_iteration": torch.tensor(
                                    float((now - st["start"]) // steps_per_iteration), device=dev)}
  for k, t in enumerate(types):
    m = dog_type == k
    out[f"share_{t}"] = m.float().mean()
    out[f"level_{t}"] = levels[m].float().mean() if m.any() else torch.tensor(0.0, device=dev)
  return out
