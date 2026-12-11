"""Stage 2: follow waypoint routes (2a: easy terrain)."""

from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import rescue_go1_route_env_cfg
from .rl_cfg import rescue_go1_route_ppo_cfg

register_mjlab_task(
  task_id="RescueDog-Route-Easy-Go1",
  env_cfg=rescue_go1_route_env_cfg(),
  play_env_cfg=rescue_go1_route_env_cfg(play=True),
  rl_cfg=rescue_go1_route_ppo_cfg(),
  runner_cls=MjlabOnPolicyRunner,
)
