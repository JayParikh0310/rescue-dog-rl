"""Runner with a simple two-step entropy schedule.

rsl_rl keeps one fixed entropy bonus for the whole run. For the skill
curriculum continue run we want more exploration at the start (the round-3
brain has settled into a fast gait and must find a slower, careful one),
then back to the usual value. The bonus is switched after a set number of
PPO updates counted from the start of this run.
"""

import math
import tempfile
from pathlib import Path

import torch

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


class SurgeryRunner(MjlabOnPolicyRunner):
  """Run 8: continue a brain whose inputs were extended ("network surgery").

  New inputs (body-reading history, `stuck_time`) make the first layer wider.
  `load` copies every old weight to the column of the same input (for history
  terms: the newest frame) and gives the new columns weight 0, so the loaded
  brain acts exactly like the old one on day one and learns to use the new
  inputs gradually. Observation-normaliser statistics are copied the same way
  (new terms: mean 0, std 1). The optimizer is not loaded (its moments have
  the old shapes); Adam restarts.

  Because gamma changes (0.99 -> 0.995), the critic's old values are wrong for
  the new outlook. For the first `warmup_updates` PPO updates only the critic
  learns: the actor's parameters are put back after each update."""

  new_terms: tuple[str, ...] = ("stuck_time",)
  old_history: dict[str, int] = {}
  """History length per term in the checkpoint (default 1 = no history)."""
  warmup_updates: int = 100

  def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
    super().__init__(env, train_cfg, log_dir, device)
    update = self.alg.update
    count = [0]

    def warm_update(*args, **kwargs):
      if count[0] >= self.warmup_updates:
        return update(*args, **kwargs)
      actor = self.alg._raw_actor
      keep = {n: p.detach().clone() for n, p in actor.named_parameters()}
      out = update(*args, **kwargs)
      with torch.no_grad():
        for n, p in actor.named_parameters():
          p.copy_(keep[n])
      count[0] += 1
      if count[0] == self.warmup_updates:
        print(f"[SurgeryRunner] critic warm-up done after {count[0]} updates; actor learns from now on")
      return out

    self.alg.update = warm_update  # type: ignore[method-assign]

  def _column_map(self, group: str, old_width: int) -> tuple[list[int], list[int], list[int]]:
    """(new column, old column) pairs for one observation group, plus the new
    columns of brand-new terms."""
    om = self.env.unwrapped.observation_manager
    names = om.active_terms[group]
    dims = om.group_obs_term_dim[group]
    cfgs = om._group_obs_term_cfgs[group]
    new_cols, old_cols, fresh = [], [], []
    n0 = o0 = 0
    for name, dim, c in zip(names, dims, cfgs, strict=True):
      d = int(math.prod(dim))
      if name in self.new_terms:
        fresh += list(range(n0, n0 + d))
      else:
        h = c.history_length if c.history_length > 0 else 1
        fd = d // h
        oh = min(self.old_history.get(name, 1), h)  # frames the old brain had
        # history is flattened oldest -> newest: the old frames become the newest ones
        new_cols += list(range(n0 + (h - oh) * fd, n0 + d))
        old_cols += list(range(o0, o0 + oh * fd))
        o0 += oh * fd
      n0 += d
    assert o0 == old_width, f"{group}: old layout {o0} columns, checkpoint has {old_width}"
    return new_cols, old_cols, fresh

  def _expand(self, sd: dict, group: str, width: int) -> dict:
    w = sd["mlp.0.weight"]
    if w.shape[1] == width:
      return sd
    new_cols, old_cols, fresh = self._column_map(group, w.shape[1])
    nc, oc = torch.tensor(new_cols), torch.tensor(old_cols)
    w2 = torch.zeros(w.shape[0], width, dtype=w.dtype, device=w.device)
    w2[:, nc] = w[:, oc]
    sd["mlp.0.weight"] = w2
    om = self.env.unwrapped.observation_manager
    names, dims = om.active_terms[group], om.group_obs_term_dim[group]
    cfgs = om._group_obs_term_cfgs[group]
    for key, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
      if key not in sd:
        continue
      v = sd[key]
      v2 = torch.full((v.shape[0], width), fill, dtype=v.dtype, device=v.device)
      n0 = o0 = 0
      for name, dim, c in zip(names, dims, cfgs, strict=True):
        d = int(math.prod(dim))
        if name not in self.new_terms:
          h = c.history_length if c.history_length > 0 else 1
          fd = d // h
          oh = min(self.old_history.get(name, 1), h)
          for k in range(h):  # extra (older) frames get the oldest old frame's stats
            j = max(0, k - (h - oh))
            v2[:, n0 + k * fd:n0 + (k + 1) * fd] = v[:, o0 + j * fd:o0 + (j + 1) * fd]
          o0 += oh * fd
        n0 += d
      sd[key] = v2
    print(f"[SurgeryRunner] {group}: input {w.shape[1]} -> {width} "
          f"({len(old_cols)} copied, {width - len(old_cols)} new at weight 0)")
    return sd

  def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
           map_location: str | None = None) -> dict:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    actor_w = self.alg._raw_actor.state_dict()["mlp.0.weight"].shape[1]
    critic_w = self.alg._raw_critic.state_dict()["mlp.0.weight"].shape[1]
    if ck["actor_state_dict"]["mlp.0.weight"].shape[1] == actor_w and \
       ck["critic_state_dict"]["mlp.0.weight"].shape[1] == critic_w:
      return super().load(path, load_cfg, strict, map_location)
    ck["actor_state_dict"] = self._expand(ck["actor_state_dict"], "actor", actor_w)
    ck["critic_state_dict"] = self._expand(ck["critic_state_dict"], "critic", critic_w)
    tmp = Path(tempfile.mkdtemp()) / "expanded.pt"
    torch.save(ck, tmp)
    cfg = dict(load_cfg) if load_cfg is not None else {"actor": True, "critic": True, "iteration": True}
    cfg["optimizer"] = False
    return super().load(str(tmp), cfg, strict, map_location)


class Stage3Runner(SurgeryRunner):
  """Stage 3a: continues a Run 9 brain. The actor's body memory grows from 6
  to 15 frames (old frames -> newest 6, the 9 older ones start at weight 0);
  the critic gets new inputs `foot_friction` and `payload` (weight 0). The
  critic warms up for 100 updates (new inputs, new failure costs)."""

  new_terms = ("foot_friction", "payload")
  old_history = {n: 6 for n in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")}
