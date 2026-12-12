"""PPO settings for route following (same network and PPO settings as mjlab's Go1)."""

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity.config.go1.rl_cfg import unitree_go1_ppo_runner_cfg


def rescue_go1_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_go1_ppo_runner_cfg()
  cfg.experiment_name = "rescue_go1_route"
  cfg.save_interval = 5
  cfg.max_iterations = 1500
  return cfg


def rescue_go1_rubble_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """Stage 2b. Lower entropy bonus: in 2a the action noise grew back to 1.0
  (it never settled), so the brain kept experimenting and its no-noise
  behaviour stayed unpolished (freezing with the waypoint behind)."""
  cfg = rescue_go1_route_ppo_cfg()
  cfg.experiment_name = "rescue_go1_rubble"
  cfg.algorithm.entropy_coef = 0.005
  cfg.max_iterations = 3000
  return cfg


def rescue_go1_skill_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """Stage 2b v2: fresh brain (512-256-128 actor and critic, as before), one
  long run covering both curriculum phases."""
  cfg = rescue_go1_rubble_route_ppo_cfg()
  cfg.experiment_name = "rescue_go1_skill"
  cfg.max_iterations = 9000
  return cfg
