"""Stage 2: follow waypoint routes (2a: easy terrain, 2b: rubble levels 0-4,
2b v2: skill curriculum with memory)."""

from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import (
  rescue_go1_slippery_route_env_cfg,
  rescue_go1_practice_only_route_env_cfg,
  rescue_go1_headup_route_env_cfg,
  rescue_go1_ladder_route_env_cfg,
  rescue_go1_memory_route_env_cfg,
  rescue_go1_route_env_cfg,
  rescue_go1_rubble_route_env_cfg,
  rescue_go1_skill_cont_route_env_cfg,
  rescue_go1_skill_route_env_cfg,
)
from .rl_cfg import (
  rescue_go1_slippery_route_ppo_cfg,
  rescue_go1_headup_route_ppo_cfg,
  rescue_go1_ladder_route_ppo_cfg,
  rescue_go1_memory_route_ppo_cfg,
  rescue_go1_route_ppo_cfg,
  rescue_go1_rubble_route_ppo_cfg,
  rescue_go1_skill_cont_route_ppo_cfg,
  rescue_go1_skill_route_ppo_cfg,
)
from .runner import EntropyScheduleRunner, Stage3Runner, SurgeryRunner

register_mjlab_task(
  task_id="RescueDog-Route-Easy-Go1",
  env_cfg=rescue_go1_route_env_cfg(),
  play_env_cfg=rescue_go1_route_env_cfg(play=True),
  rl_cfg=rescue_go1_route_ppo_cfg(),
  runner_cls=MjlabOnPolicyRunner,
)

register_mjlab_task(
  task_id="RescueDog-Route-Rubble-Go1",
  env_cfg=rescue_go1_rubble_route_env_cfg(),
  play_env_cfg=rescue_go1_rubble_route_env_cfg(play=True),
  rl_cfg=rescue_go1_rubble_route_ppo_cfg(),
  runner_cls=MjlabOnPolicyRunner,
)

register_mjlab_task(
  task_id="RescueDog-Route-Skill-Go1",
  env_cfg=rescue_go1_skill_route_env_cfg(),
  play_env_cfg=rescue_go1_skill_route_env_cfg(play=True),
  rl_cfg=rescue_go1_skill_route_ppo_cfg(),
  runner_cls=MjlabOnPolicyRunner,
)

register_mjlab_task(
  task_id="RescueDog-Route-SkillCont-Go1",
  env_cfg=rescue_go1_skill_cont_route_env_cfg(),
  play_env_cfg=rescue_go1_skill_cont_route_env_cfg(play=True),
  rl_cfg=rescue_go1_skill_cont_route_ppo_cfg(),
  runner_cls=EntropyScheduleRunner,
)

register_mjlab_task(
  task_id="RescueDog-Route-Ladder-Go1",
  env_cfg=rescue_go1_ladder_route_env_cfg(),
  play_env_cfg=rescue_go1_ladder_route_env_cfg(play=True),
  rl_cfg=rescue_go1_ladder_route_ppo_cfg(),
  runner_cls=MjlabOnPolicyRunner,
)

register_mjlab_task(
  task_id="RescueDog-Route-Memory-Go1",
  env_cfg=rescue_go1_memory_route_env_cfg(),
  play_env_cfg=rescue_go1_memory_route_env_cfg(play=True),
  rl_cfg=rescue_go1_memory_route_ppo_cfg(),
  runner_cls=SurgeryRunner,
)

register_mjlab_task(
  task_id="RescueDog-Route-HeadUp-Go1",
  env_cfg=rescue_go1_headup_route_env_cfg(),
  play_env_cfg=rescue_go1_headup_route_env_cfg(play=True),
  rl_cfg=rescue_go1_headup_route_ppo_cfg(),
  runner_cls=SurgeryRunner,
)

register_mjlab_task(
  task_id="RescueDog-Route-PracticeOnly-Go1",
  env_cfg=rescue_go1_practice_only_route_env_cfg(),
  play_env_cfg=rescue_go1_practice_only_route_env_cfg(play=True),
  rl_cfg=rescue_go1_headup_route_ppo_cfg(),
  runner_cls=SurgeryRunner,
)

register_mjlab_task(
  task_id="RescueDog-Route-Slippery-Go1",
  env_cfg=rescue_go1_slippery_route_env_cfg(),
  play_env_cfg=rescue_go1_slippery_route_env_cfg(play=True),
  rl_cfg=rescue_go1_slippery_route_ppo_cfg(),
  runner_cls=Stage3Runner,
)
