"""Runner with a simple two-step entropy schedule.

rsl_rl keeps one fixed entropy bonus for the whole run. For the skill
curriculum continue run we want more exploration at the start (the round-3
brain has settled into a fast gait and must find a slower, careful one),
then back to the usual value. The bonus is switched after a set number of
PPO updates counted from the start of this run.
"""

from mjlab.rl.runner import MjlabOnPolicyRunner


class EntropyScheduleRunner(MjlabOnPolicyRunner):
  early_entropy_coef: float = 0.01
  early_updates: int = 1500
  """Updates (= iterations) with the higher bonus; then the cfg value."""

  def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
    super().__init__(env, train_cfg, log_dir, device)
    late = self.alg.entropy_coef
    update = self.alg.update
    count = [0]

    def scheduled_update(*args, **kwargs):
      self.alg.entropy_coef = self.early_entropy_coef if count[0] < self.early_updates else late
      count[0] += 1
      return update(*args, **kwargs)

    self.alg.update = scheduled_update  # type: ignore[method-assign]
