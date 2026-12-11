"""The A->B course: where the survivor (B) is, and whether the dog is there.

Every course tile is 12 m long (x) and 6 m wide (y). The env origin is the
tile centre. The dog spawns at A, about 4 m behind the centre (set by the
`reset_base` event), and B is placed 5-8 m further along +x, with a small
random sideways offset. A new B is drawn every episode.

The command's `.command` tensor is NOT what the policy sees as its goal (that
is `goal_position_b` in observations.py). It is a "motion intent" used only to
switch the reused velocity-task style rewards between their "moving" and
"standing" modes: a unit vector towards B while travelling, zero once the dog
is at B.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class GoalCommand(CommandTerm):
  cfg: GoalCommandCfg

  def __init__(self, cfg: GoalCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    n, dev = self.num_envs, self.device

    self.start_pos_w = torch.zeros(n, 3, device=dev)  # nominal A
    self.goal_pos_w = torch.zeros(n, 3, device=dev)  # B
    self.intent_b = torch.zeros(n, 3, device=dev)
    self.reached = torch.zeros(n, dtype=torch.bool, device=dev)

    # Logged per episode (averaged over the envs that reset).
    self.metrics["success"] = torch.zeros(n, device=dev)
    self.metrics["time_to_goal"] = torch.zeros(n, device=dev)
    self.metrics["final_distance"] = torch.zeros(n, device=dev)
    self.metrics["course_length"] = torch.zeros(n, device=dev)

  @property
  def command(self) -> torch.Tensor:
    return self.intent_b

  def distance_xy(self) -> torch.Tensor:
    """Horizontal distance from the dog's base to B, in metres."""
    return torch.norm(
      self.goal_pos_w[:, :2] - self.robot.data.root_link_pos_w[:, :2], dim=-1
    )

  def goal_vector_b(self) -> torch.Tensor:
    """Vector from the dog to B in the dog's yaw frame (x forward, y left)."""
    delta_w = self.goal_pos_w - self.robot.data.root_link_pos_w
    delta_w[:, 2] = 0.0
    return quat_apply_inverse(yaw_quat(self.robot.data.root_link_quat_w), delta_w)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Only geometry here: the robot's derived positions are stale during reset,
    # so nothing in this method reads them.
    n = len(env_ids)
    origins = self._env.scene.env_origins[env_ids]
    dist = torch.empty(n, device=self.device).uniform_(*self.cfg.goal_distance_range)
    lat = torch.empty(n, device=self.device).uniform_(*self.cfg.goal_lateral_range)

    self.start_pos_w[env_ids] = origins
    self.start_pos_w[env_ids, 0] += self.cfg.start_offset_x
    self.goal_pos_w[env_ids] = origins
    self.goal_pos_w[env_ids, 0] += self.cfg.start_offset_x + dist
    self.goal_pos_w[env_ids, 1] += lat
    self.reached[env_ids] = False
    self.metrics["course_length"][env_ids] = dist

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    vec_b = self.goal_vector_b()
    dist = torch.norm(vec_b[:, :2], dim=-1, keepdim=True)
    travelling = dist > self.cfg.reach_radius
    self.intent_b = torch.where(
      travelling, vec_b / dist.clamp(min=1e-6), torch.zeros_like(vec_b)
    )

  def _update_metrics(self) -> None:
    dist = self.distance_xy()
    self.metrics["final_distance"] = dist
    not_yet = ~self.reached
    self.metrics["time_to_goal"] += not_yet.float() * self._env.step_dt
    self.reached |= dist < self.cfg.reach_radius
    self.metrics["success"] = self.reached.float()

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    goals = self.goal_pos_w.cpu().numpy()
    starts = self.start_pos_w.cpu().numpy()
    for i in env_indices:
      g = goals[i]
      visualizer.add_cylinder(
        g, g + [0.0, 0.0, self.cfg.viz_pole_height], 0.04, (1.0, 0.45, 0.0, 0.9)
      )
      visualizer.add_sphere(
        g + [0.0, 0.0, self.cfg.viz_pole_height], 0.1, (1.0, 0.1, 0.1, 0.9)
      )
      s = starts[i]
      visualizer.add_cylinder(s, s + [0.0, 0.0, 0.3], 0.03, (0.1, 0.6, 1.0, 0.8))


@dataclass(kw_only=True)
class GoalCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # once per episode
  start_offset_x: float = -4.0
  """A's x position relative to the tile centre (must match the reset_base event)."""
  goal_distance_range: tuple[float, float] = (5.0, 8.0)
  """How far B is from A along the course, in metres."""
  goal_lateral_range: tuple[float, float] = (-1.0, 1.0)
  """B's sideways offset from the course centre line, in metres."""
  reach_radius: float = 0.4
  """The dog counts as 'at B' when its base is within this horizontal distance."""
  viz_pole_height: float = 1.0

  def build(self, env: ManagerBasedRlEnv) -> GoalCommand:
    return GoalCommand(self, env)
