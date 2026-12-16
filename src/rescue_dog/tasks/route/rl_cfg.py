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


def rescue_go1_skill_cont_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """Skill curriculum, continuing the Stage 2b round-3 brain. Logged under
  the rubble experiment (same brain lineage), so `--agent.load-run` finds the
  round-3 run. Entropy bonus 0.01 for the first 1500 iterations, then 0.005
  (see runner.EntropyScheduleRunner)."""
  cfg = rescue_go1_rubble_route_ppo_cfg()
  cfg.max_iterations = 5000
  return cfg


def rescue_go1_ladder_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """Run 7: continues round 3 (`rescue_go1_rubble` experiment, entropy 0.005,
  no entropy schedule)."""
  cfg = rescue_go1_rubble_route_ppo_cfg()
  cfg.max_iterations = 8000
  cfg.save_interval = 10
  return cfg


def rescue_go1_memory_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """Run 8: continues the Run 7 brain with new inputs (runner.SurgeryRunner).
  gamma 0.99 -> 0.995: the dog looks ~4 s ahead instead of ~2 s (at 50
  decisions/s), so the cost of freezing (stuck ending after 8 s) and of
  reaching a crest too fast (fall 1-2 s later) become visible to it.
  Checkpoints every 50 iterations (Run 7's every-10 used 8.6 GB)."""
  cfg = rescue_go1_ladder_route_ppo_cfg()
  cfg.algorithm.gamma = 0.995
  cfg.max_iterations = 8000
  cfg.save_interval = 50
  return cfg


def rescue_go1_headup_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """Run 9: continues Run 8 (same inputs, same PPO settings). The critic gets
  100 updates of warm-up (runner.SurgeryRunner) for the new penalty terms."""
  cfg = rescue_go1_memory_route_ppo_cfg()
  cfg.max_iterations = 6000
  return cfg


def rescue_go1_slippery_route_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
  """Stage 3a: continues Run 9 (runner.Stage3Runner), same PPO settings."""
  cfg = rescue_go1_headup_route_ppo_cfg()
  cfg.max_iterations = 6000
  return cfg
