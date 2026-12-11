"""PPO settings for route following (same network and PPO settings as mjlab's Go1)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity.config.go1.rl_cfg import unitree_go1_ppo_runner_cfg


def rescue_go1_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_go1_ppo_runner_cfg()
  cfg.experiment_name = "rescue_go1_route"
  cfg.save_interval = 5
  cfg.max_iterations = 1500
  return cfg
