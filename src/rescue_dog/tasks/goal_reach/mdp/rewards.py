"""Goal-reaching rewards for the A->B task.

mjlab multiplies every reward by the step length dt (0.02 s), so a weight is
"reward per second". One-off events (arriving, falling) return 1/dt on the
step they happen, so their weight is the actual one-off amount.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from .goal_command import GoalCommand

_ROBOT = SceneEntityCfg("robot")


def _goal_term(env: ManagerBasedRlEnv, command_name: str) -> GoalCommand:
  return env.command_manager.get_term(command_name)  # type: ignore[return-value]


class progress:
  """Speed towards B (metres closer per second), clipped to +-max_speed.

  Summed over an episode this is (start distance - end distance): walking
  back and forth earns nothing net, so it can't be farmed. This is
  potential-based reward shaping. The first step after a reset gives 0, so a
  respawn can never count as "progress".
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.prev = torch.zeros(env.num_envs, device=env.device)
    self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(
    self, env: ManagerBasedRlEnv, command_name: str = "goal", max_speed: float = 2.0
  ) -> torch.Tensor:
    dist = _goal_term(env, command_name).distance_xy()
    rate = (self.prev - dist) / env.step_dt
    out = torch.where(
      self.fresh, torch.zeros_like(dist), rate.clamp(-max_speed, max_speed)
    )
    self.prev = dist
    self.fresh[:] = False
    return out

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.fresh[slice(None) if env_ids is None else env_ids] = True


class reach_goal:
  """One-off bonus the first time the dog gets within the reach radius of B."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.paid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, command_name: str = "goal") -> torch.Tensor:
    term = _goal_term(env, command_name)
    arrived = term.distance_xy() < term.cfg.reach_radius
    pay = arrived & ~self.paid
    self.paid |= arrived
    return pay.float() / env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.paid[slice(None) if env_ids is None else env_ids] = False


def stand_at_goal(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  radius: float = 0.5,
  std: float = 0.5,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Per second spent at B calmly (low speed and turning rate). 0 elsewhere."""
  asset: Entity = env.scene[asset_cfg.name]
  at_goal = _goal_term(env, command_name).distance_xy() < radius
  v = asset.data.root_link_lin_vel_b[:, :2]
  wz = asset.data.root_link_ang_vel_b[:, 2]
  motion = torch.sum(v**2, dim=-1) + 0.25 * wz**2
  return at_goal.float() * torch.exp(-motion / std**2)


def time_penalty(env: ManagerBasedRlEnv, command_name: str = "goal") -> torch.Tensor:
  """1 for every second not yet at B (use a negative weight)."""
  term = _goal_term(env, command_name)
  return (term.distance_xy() >= term.cfg.reach_radius).float()


def heading_to_goal(
  env: ManagerBasedRlEnv,
  command_name: str = "goal",
  min_distance: float = 1.0,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """cos(angle between the dog's nose and B): +1 facing B, -1 facing away.

  Only while further than `min_distance`, so the dog can turn freely at B.
  """
  term = _goal_term(env, command_name)
  vec_b = term.goal_vector_b()[:, :2]
  dist = torch.norm(vec_b, dim=-1)
  cos = vec_b[:, 0] / dist.clamp(min=1e-6)
  return cos * (dist > min_distance).float()


def termination_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
  """1/dt on the step the episode ends badly (fall, illegal contact, strayed)."""
  return env.termination_manager.terminated.float() / env.step_dt

