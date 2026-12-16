"""Where do dogs fail on hard mixed rubble? (diagnosis, no rendering)

Puts dogs on the unseen mixed-rubble tiles of levels 3 and 4 (the same exam as
`eval_levels.py --task rubble`) and, every step, records for each dog:
  - ground slope along its heading (height 0.3 m ahead minus 0.3 m behind),
  - its speed, and the gap to the nearest 3D rubble piece.
When a round ends in failure, the values from 0.3 s before are filed under
the failure reason. Time spent in each situation is counted too, so we get a
failure *rate* per situation (failures per minute spent there), which is fair
even if the dog rarely goes there.

  uv run python scripts/fall_analysis.py --checkpoint <model.pt> --label run6
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from rescue_dog.tasks.route.env_cfg import apply_memory_inputs, RUBBLE_VARIANTS, rubble_route_terrain_cfg

TASK = "RescueDog-Route-Rubble-Go1"
LAG = 15  # steps (0.3 s) before the end of the round


def situation(slope_deg: np.ndarray, gap: np.ndarray) -> np.ndarray:
  """0 flat-ish, 1 uphill > 12 deg, 2 downhill > 12 deg; +3 if a piece is within 0.3 m."""
  s = np.where(slope_deg > 12, 1, np.where(slope_deg < -12, 2, 0))
  return s + 3 * (gap < 0.3)


def classify_hit(h: dict, slope: float, slope_ahead: float, gap: float) -> dict:
  """Describe one body hit: which part, pushed from where, on what, in what pose."""
  pf = h["part_force"]
  part = 1 if (pf[1] > 10 and pf[1] >= pf[0]) else 0  # 0 trunk, 1 head
  g = part if h["found"][part] > 0 else (1 - part if h["found"][1 - part] > 0 else -1)
  q = h["quat"].unsqueeze(0)
  root = h["root"]
  gb = h["grav_b"]
  out = {"part": ("trunk", "head")[part], "slope": slope, "slope_ahead": slope_ahead, "gap": gap,
         "pitch": float(np.degrees(np.arcsin(np.clip(float(gb[0]), -1, 1)))),  # + = nose down
         "roll": float(np.degrees(np.arcsin(np.clip(float(gb[1]), -1, 1)))),
         "speed": float(torch.norm(h["vel_b"][:2])),
         "clear": float(root[2] - h["g_root"])}
  if g < 0:
    out.update(push="?", place="?", surface="?")
    return out
  pos, nrm = h["pos"][g], h["normal"][g]
  rel = quat_apply_inverse(q, (pos - root).unsqueeze(0))[0]
  push = quat_apply_inverse(q, (-nrm).unsqueeze(0))[0]  # force direction on the dog, body frame
  ax = int(torch.argmax(push.abs()))
  out["push"] = (("from behind" if push[0] > 0 else "from the front"), "from the side",
                 ("from below" if push[2] > 0 else "from above"))[ax]
  out["place"] = ("front" if rel[0] > 0.1 else "rear" if rel[0] < -0.1 else "middle") + \
                 (" underside" if rel[2] < -0.03 else " side/top")
  out["surface"] = "ground/step edge" if float(pos[2] - h["g_contact"][g]) < 0.05 else "3D piece"
  return out


def report_hits(hs: list[dict]) -> None:
  if not hs:
    return
  n = len(hs)
  print(f"  body hits ({n}), at the moment the rule fired:")

  def share(key):
    vals = [h.get(key, "?") for h in hs]
    u = sorted(set(vals), key=lambda v: -vals.count(v))
    return ", ".join(f"{v} {vals.count(v)} ({vals.count(v) / n:.0%})" for v in u)
  print(f"    part           : {share('part')}")
  print(f"    pushed         : {share('push')}")
  print(f"    where on body  : {share('place')}")
  print(f"    surface        : {share('surface')}")
  combo = [f"{h['part']} {h['place']}, pushed {h['push']}, on {h['surface']}" for h in hs]
  u = sorted(set(combo), key=lambda v: -combo.count(v))[:6]
  print("    most common    :")
  for c in u:
    print(f"      {combo.count(c):3d}  {c}")
  pitch = np.array([h["pitch"] for h in hs]); roll = np.array([h["roll"] for h in hs])
  sp = np.array([h["speed"] for h in hs]); clr = np.array([h["clear"] for h in hs])
  tip = (np.abs(pitch) > 30) | (np.abs(roll) > 30)
  print(f"    body pose      : tilted >30 deg {tip.mean():.0%}; pitch median {np.median(pitch):+.0f} deg "
        f"(+ = nose down), |roll| median {np.median(np.abs(roll)):.0f} deg; speed median {np.median(sp):.2f} m/s")
  print(f"    trunk centre above the ground under it: median {np.median(clr):.2f} m "
        f"(normal standing ~0.30), 10th pct {np.percentile(clr, 10):.2f}")
  sl = np.array([h["slope"] for h in hs]); sa = np.array([h["slope_ahead"] for h in hs])
  gp = np.array([h["gap"] for h in hs])
  crest = (sa - sl) < -12
  ctx = np.where(crest, "at a crest", np.where(sl < -12, "downhill >12", np.where(sl > 12, "uphill >12", "flat/gentle")))
  print("    terrain        : " + ", ".join(f"{c} {np.sum(ctx == c)}" for c in ("at a crest", "downhill >12", "uphill >12", "flat/gentle"))
        + f"; 3D piece within 0.3 m: {np.mean(gp < 0.3):.0%}")


NAMES = ["flat/gentle", "uphill >12deg", "downhill >12deg",
         "flat, piece <0.3m", "uphill, piece <0.3m", "downhill, piece <0.3m"]


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--label", default="")
  p.add_argument("--terrain-seed", type=int, default=2027)
  p.add_argument("--dogs-per-tile", type=int, default=4)
  p.add_argument("--seconds", type=float, default=90.0)
  p.add_argument("--levels", default="3,4")
  p.add_argument("--memory", action="store_true", help="Run 8 brain inputs (history + stuck timer)")
  p.add_argument("--stage3", action="store_true", help="Stage 3 brain inputs (0.3 s memory)")
  p.add_argument("--wet", type=float, default=None,
                 help="Stage 3 slippery ground at this fixed level 0-1 (grip per round + wet patches)")
  p.add_argument("--stochastic", action="store_true", help="sample actions with the training noise")
  a = p.parse_args()

  levels = [int(x) for x in a.levels.split(",")]
  cfg = load_env_cfg(TASK, play=True)
  if a.memory:
    apply_memory_inputs(cfg)
  if a.stage3:
    from rescue_dog.tasks.route.env_cfg import apply_stage3_inputs
    apply_stage3_inputs(cfg)
  if a.wet is not None:
    from rescue_dog.tasks.route.env_cfg import apply_slippery
    apply_slippery(cfg, start_level=a.wet, adaptive=False)
  cfg.scene.terrain.terrain_generator = rubble_route_terrain_cfg(num_cols=RUBBLE_VARIANTS,
                                                                 seed=a.terrain_seed)
  cfg.curriculum = {}
  # Body-hit probe (analysis only, the brain never sees it): where and in
  # which direction the trunk / head touched, in world coordinates.
  cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
    name="trunk_probe",
    primary=ContactMatch(mode="geom", entity="robot", pattern=("trunk_collision", "head_collision")),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force", "pos", "normal"), reduce="maxforce", num_slots=1),)
  # Wrap the body-hit rule so the moment it fires is recorded before the reset.
  HIT: list[dict] = []
  trunk_term = cfg.terminations["trunk_contact"]
  orig_fn = trunk_term.func

  def trunk_contact_logged(env, **kw):
    fired = orig_fn(env, **kw)
    if fired.any():
      ids = torch.nonzero(fired).flatten()
      tg = env.scene["trunk_ground_touch"].data
      fh = torch.norm(tg.force_history[ids], dim=-1)  # [k, 2 geoms, H]
      part_force = fh.max(-1).values  # [k, 2]: trunk, head
      pr = env.scene["trunk_probe"].data
      rob = env.scene["robot"].data
      q = rob.root_link_quat_w[ids]
      g_root = ground(rob.root_link_pos_w[:, :2])[ids]
      g_contact = torch.stack([ground(pr.pos[:, k, :2]) for k in range(pr.pos.shape[1])], -1)[ids]
      HIT.append({"g_root": g_root.cpu(), "g_contact": g_contact.cpu(),"ids": ids.cpu(), "part_force": part_force.cpu(),
                  "found": pr.found[ids].cpu(), "pos": pr.pos[ids].cpu(), "normal": pr.normal[ids].cpu(),
                  "root": rob.root_link_pos_w[ids].cpu(), "quat": q.cpu(),
                  "grav_b": rob.projected_gravity_b[ids].cpu(),
                  "vel_b": rob.root_link_lin_vel_b[ids].cpu()})
    return fired

  trunk_term.func = trunk_contact_logged
  per, NCOL = a.dogs_per_tile, RUBBLE_VARIANTS
  n = len(levels) * NCOL * per
  cfg.scene.num_envs = n
  cfg.commands["route"].debug_vis = False
  dev = "cuda:0"
  base = ManagerBasedRlEnv(cfg=cfg, device=dev)
  env = RslRlVecEnvWrapper(base)
  ter = base.scene.terrain
  tile = torch.arange(n, device=dev) // per
  ter.terrain_levels[:] = torch.tensor(levels, device=dev)[tile // NCOL]
  ter.terrain_types[:] = tile % NCOL
  base.scene.env_origins[:] = ter.terrain_origins[ter.terrain_levels, ter.terrain_types]
  env.reset()
  runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(TASK)), device=dev)
  runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  route = base.command_manager.get_term("route")
  route._build_ground()
  tm = base.termination_manager
  robot = base.scene["robot"]
  G, P = route._ground, route._pieces
  half, res, cols = route._tile_half, route._tile_res, route._tile_cols
  N = G.shape[-1]
  tid = ter.terrain_levels * cols + ter.terrain_types
  lv_np = ter.terrain_levels.cpu().numpy()

  def ground(xy: torch.Tensor) -> torch.Tensor:
    local = xy - (base.scene.env_origins[:, :2] - half)
    ix = (local[:, 0] / res).long().clamp(0, N - 1)
    iy = (local[:, 1] / res).long().clamp(0, N - 1)
    return G[tid, ix, iy]

  hist = []  # ring of (slope, speed, gap, slope_ahead, done_frac) arrays
  BINS = [-90, -20, -12, -5, 5, 12, 20, 90]
  BIN_NAMES = ["down >20", "down 12-20", "down 5-12", "flat +-5", "up 5-12", "up 12-20", "up >20"]
  nb = len(BIN_NAMES)
  spd_sum = {lv: np.zeros(nb) for lv in levels}
  spd_samples = {lv: [[] for _ in range(nb)] for lv in levels}
  bin_time = {lv: np.zeros(nb) for lv in levels}
  bin_fail = {lv: np.zeros(nb) for lv in levels}
  bin_fail_speed = {lv: [[] for _ in range(nb)] for lv in levels}
  crest_time = {lv: 0.0 for lv in levels}
  crest_fail = {lv: 0 for lv in levels}
  frac_fail = {lv: [] for lv in levels}
  bin_dist = {lv: np.zeros(nb) for lv in levels}
  STUCK_KINDS = ("blocked by piece", "sudden step ahead", "smooth slope ahead", "open/gentle ground")
  stuck_ctx = {lv: {k: [] for k in STUCK_KINDS} for lv in levels}  # kind -> list of (size, speed)
  hits = {lv: [] for lv in levels}  # body-hit records, see classify_hit
  path_r = torch.arange(1, int(0.8 / res) + 1, device=dev, dtype=torch.float32) * res  # 0.8 m, cell by cell
  time_in = {lv: np.zeros(6) for lv in levels}
  fails = {lv: {} for lv in levels}  # reason -> counts per situation
  speeds_fail, speeds_all = [], []
  reached = {lv: 0 for lv in levels}
  arrived = torch.zeros(n, dtype=torch.bool, device=dev)
  obs = env.get_observations()
  steps = int(a.seconds / base.step_dt)
  with torch.no_grad():
    for k in range(steps):
      pos = robot.data.root_link_pos_w
      q = robot.data.root_link_quat_w  # wxyz
      yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
      fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
      dh = ground(pos[:, :2] + 0.3 * fwd) - ground(pos[:, :2] - 0.3 * fwd)
      slope = torch.rad2deg(torch.atan2(dh, torch.full_like(dh, 0.6)))
      speed = torch.norm(robot.data.root_link_lin_vel_b[:, :2], dim=-1)
      gap = (torch.norm(pos[:, None, :2] - P[tid][:, :, :2], dim=-1) - P[tid][:, :, 2]).min(-1).values
      # slope of the ground just ahead (0.3 -> 1.0 m in front): a crest is where
      # the ground ahead falls away much more steeply than under the dog
      dh2 = ground(pos[:, :2] + 1.0 * fwd) - ground(pos[:, :2] + 0.3 * fwd)
      slope_ahead = torch.rad2deg(torch.atan2(dh2, torch.full_like(dh2, 0.7)))
      done_frac = 1.0 - route.route_left() / route.route_length.clamp(min=1e-6)
      # biggest rise in the next 0.6 m towards the current waypoint (steps, walls)
      to_wp = route.current_w()[:, :2] - pos[:, :2]
      to_wp = to_wp / torch.norm(to_wp, dim=-1, keepdim=True).clamp(min=1e-6)
      here = ground(pos[:, :2])
      prof = torch.stack([here] + [ground(pos[:, :2] + r * to_wp) for r in path_r.tolist()], -1)
      jump = (prof[:, 1:] - prof[:, :-1]).max(-1).values  # biggest rise between neighbouring cells
      i65 = min(int(round(0.65 / res)), prof.shape[1] - 1)
      climb = torch.rad2deg(torch.atan2(prof[:, i65] - here, torch.full_like(here, i65 * res)))
      rec = (slope.cpu().numpy(), speed.cpu().numpy(), gap.cpu().numpy(),
             slope_ahead.cpu().numpy(), done_frac.cpu().numpy(), jump.cpu().numpy(), climb.cpu().numpy())
      hist.append(rec)
      if len(hist) > LAG + 1:
        hist.pop(0)
      sit = situation(rec[0], rec[2])
      moving = ~route.finished.cpu().numpy()
      for lv in levels:
        m = (lv_np == lv) & moving
        time_in[lv] += np.bincount(sit[m], minlength=6) * base.step_dt
        b = np.digitize(rec[0][m], BINS[1:-1])
        bin_time[lv] += np.bincount(b, minlength=nb) * base.step_dt
        bin_dist[lv] += np.bincount(b, weights=rec[1][m], minlength=nb) * base.step_dt
        if k % 10 == 0:
          for j in range(nb):
            spd_samples[lv][j].extend(rec[1][m][b == j].tolist())
        crest = (rec[3][m] - rec[0][m]) < -12
        crest_time[lv] += float(crest.sum()) * base.step_dt
      speeds_all.append(rec[1][moving])

      act = policy(obs, stochastic_output=True) if a.stochastic else policy(obs)
      obs, _, dones, _ = env.step(act)
      hit_now = {}
      for h in HIT:
        for j, e in enumerate(h["ids"].tolist()):
          hit_now[e] = {k: v[j] for k, v in h.items() if k != "ids"}
      HIT.clear()
      new = (route.time_at_goal > 0) & (route.time_at_goal <= base.step_dt + 1e-6) & ~arrived
      for i in torch.nonzero(new).flatten().tolist():
        reached[int(lv_np[i])] += 1
      arrived |= new
      d = dones.bool()
      if d.any():
        arr = arrived.cpu().numpy()
        why = {nm: tm.get_term(nm).cpu().numpy() for nm in tm.active_terms}
        old = hist[0]
        for i in torch.nonzero(d).flatten().tolist():
          if arr[i]:
            continue
          names = [nm for nm, v in why.items() if v[i] and nm != "rested_at_goal"]
          key = names[0] if names else "time_out"
          s_i = int(situation(old[0][i:i + 1], old[2][i:i + 1])[0])
          c = fails[int(lv_np[i])].setdefault(key, np.zeros(6, int))
          c[s_i] += 1
          speeds_fail.append(old[1][i])
          lv_i = int(lv_np[i])
          j = int(np.digitize(old[0][i], BINS[1:-1]))
          bin_fail[lv_i][j] += 1
          bin_fail_speed[lv_i][j].append(float(old[1][i]))
          crest_fail[lv_i] += int((old[3][i] - old[0][i]) < -12)
          frac_fail[lv_i].append(float(old[4][i]))
          if key == "trunk_contact" and i in hit_now:
            last = hist[-1]
            hits[lv_i].append(classify_hit(hit_now[i], slope=float(last[0][i]),
                                           slope_ahead=float(last[3][i]), gap=float(last[2][i])))
          if key == "stuck":
            if old[2][i] < 0.4:
              kind, size = "blocked by piece", float(old[2][i])
            elif old[5][i] > 0.08:
              kind, size = "sudden step ahead", float(old[5][i])
            elif old[6][i] > 10:
              kind, size = "smooth slope ahead", float(old[6][i])
            else:
              kind, size = "open/gentle ground", float(old[6][i])
            stuck_ctx[lv_i][kind].append((size, float(old[1][i])))
        arrived[d] = False

  print(f"\n=== {a.label}  {a.checkpoint}  ({'stochastic actions' if a.stochastic else 'deterministic actions'})")
  print(f"unseen mixed rubble seed {a.terrain_seed}, {per} dogs x {NCOL} tiles per level, {a.seconds:.0f} s")
  sa = np.concatenate(speeds_all)
  print(f"speed while walking: median {np.median(sa):.2f} m/s, 90th pct {np.percentile(sa, 90):.2f}; "
        f"0.3 s before failures: median {np.median(speeds_fail):.2f} m/s" if speeds_fail else "")
  for lv in levels:
    tot_f = sum(int(v.sum()) for v in fails[lv].values())
    print(f"\nlevel {lv}: reached {reached[lv]}, failed {tot_f}  "
          f"({', '.join(f'{k} {int(v.sum())}' for k, v in fails[lv].items())})")
    allf = sum(fails[lv].values()) if fails[lv] else np.zeros(6)
    print("  situation (0.3 s before) | share of walking time | share of failures | failures per minute there")
    tt = time_in[lv].sum()
    for s in range(6):
      rate = allf[s] / max(time_in[lv][s] / 60, 1e-9)
      print(f"  {NAMES[s]:24s} | {time_in[lv][s] / tt:20.0%} | {allf[s] / max(tot_f, 1):17.0%} | "
            f"{rate:8.2f}")
    print("  slope under the dog (deg) | time share | median walking speed | failures | per minute | per 100 m | median speed 0.3 s before failing")
    bt = bin_time[lv].sum()
    for j in range(nb):
      sp = np.median(spd_samples[lv][j]) if spd_samples[lv][j] else float("nan")
      fs = np.median(bin_fail_speed[lv][j]) if bin_fail_speed[lv][j] else float("nan")
      print(f"  {BIN_NAMES[j]:25s} | {bin_time[lv][j] / bt:10.1%} | {sp:20.2f} | {int(bin_fail[lv][j]):8d} | "
            f"{bin_fail[lv][j] / max(bin_time[lv][j] / 60, 1e-9):10.2f} | "
            f"{100 * bin_fail[lv][j] / max(bin_dist[lv][j], 1e-9):9.1f} | {fs:.2f}")
    down = slice(0, 3); up = slice(4, 7)
    for nm, sl_ in (("all downhill >5 deg", down), ("flat +-5 deg", slice(3, 4)), ("all uphill >5 deg", up)):
      print(f"  -> {nm:20s}: {100 * bin_fail[lv][sl_].sum() / max(bin_dist[lv][sl_].sum(), 1e-9):5.1f} failures per 100 m"
            f" ({int(bin_fail[lv][sl_].sum())} failures over {bin_dist[lv][sl_].sum():.0f} m)")
    nst = sum(len(v) for v in stuck_ctx[lv].values())
    print(f"  stuck endings ({nst}), by the ground towards the waypoint 0.3 s before:")
    units = {"blocked by piece": ("gap to piece", "m"), "sudden step ahead": ("step height", "m"),
             "smooth slope ahead": ("climb angle over 0.65 m", "deg"), "open/gentle ground": ("climb angle", "deg")}
    for kind, v in stuck_ctx[lv].items():
      if not v:
        print(f"    {kind:20s}: 0")
        continue
      sz = np.array([x[0] for x in v]); sp = np.array([x[1] for x in v])
      nm, u = units[kind]
      print(f"    {kind:20s}: {len(v):3d} ({len(v) / max(nst, 1):.0%})  {nm}: median {np.median(sz):.2f} {u}, "
            f"range {sz.min():.2f}-{sz.max():.2f}; standing still (<0.1 m/s): {np.mean(sp < 0.1):.0%}")
    report_hits(hits[lv])
    st = np.array([x[0] for x in stuck_ctx[lv]["sudden step ahead"]])
    if len(st):
      print(f"      step heights: <15 cm {np.sum(st < 0.15)}, 15-22 cm {np.sum((st >= 0.15) & (st < 0.22))}, "
            f">=22 cm {np.sum(st >= 0.22)}")
    sl = np.array([x[0] for x in stuck_ctx[lv]["smooth slope ahead"]])
    if len(sl):
      print(f"      slope angles: 10-15 deg {np.sum(sl < 15)}, 15-25 deg {np.sum((sl >= 15) & (sl < 25))}, "
            f">=25 deg {np.sum(sl >= 25)}")
    ct = crest_time[lv]
    print(f"  at a crest (ground ahead >12 deg steeper downwards): time share {ct / bt:.1%}, "
          f"failures {crest_fail[lv]} ({crest_fail[lv] / max(tot_f, 1):.0%} of failures), "
          f"{crest_fail[lv] / max(ct / 60, 1e-9):.2f} per minute")
    ff = np.array(frac_fail[lv])
    if len(ff):
      print(f"  route covered before failing: median {np.median(ff):.0%}, "
            f"failed in first quarter {np.mean(ff < 0.25):.0%}, after half {np.mean(ff > 0.5):.0%}")
  env.close()


if __name__ == "__main__":
  main()
