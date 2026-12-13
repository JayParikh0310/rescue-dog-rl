"""Collapsed-building rubble tiles (Stage 2b: levels 0-4). Version 2.

Real rubble is a pile: lumpy mounds of broken material, rough everywhere,
small pieces sticking out, and now and then a big slab, beam or column that
needs a real climb. A tile is built in two layers:

1. Heightfield (fast to collide with and to ray-cast), 5 cm grid:
   - smooth debris mounds (piles), taller on higher levels,
   - a rough debris floor of small chunks everywhere (no flat ground),
   - bigger blocks and broken slabs lying on the pile.
2. Real 3D pieces from level 2 up (static boxes, cylinders and irregular
   convex meshes): pipes and columns, leaning slabs with a gap underneath
   (lean-to), beams, broken concrete lumps. They add undersides and edges a
   heightfield can't, e.g. a foot catching on a pipe.

Everything sits on (drapes over) the pile surface, and each level caps the
biggest single step (STEP_CAP). Pile height matters less than step size,
slope and clutter: piles keep slopes below ~30 degrees.

Mixed tiles (Jay's idea): the tile is split into 2 x 2 m patches; a level-N
tile has ~50% level-N patches, ~20% level N-1, ~30% easier. Features take the
level of the patch they sit in. The spawn area (tile centre) is only lightly
rough and has no 3D pieces.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy import ndimage

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

MAX_LEVEL = 4

STEP_CAP = (0.06, 0.10, 0.14, 0.18, 0.22)
"""Biggest single step (m) a feature of this level may create."""
FLOOR_CHUNK_H = ((0.015, 0.04), (0.02, 0.05), (0.03, 0.08), (0.03, 0.09), (0.04, 0.10))
FLOOR_DENSITY = (2.0, 3.0, 4.0, 5.0, 6.0)
"""Small chunks per square metre on the debris floor."""
MOUND_H = ((0.05, 0.15), (0.10, 0.30), (0.3, 0.7), (0.5, 1.0), (0.7, 1.4))
MOUNDS_PER_TILE = (4, 6, 7, 8, 9)
BLOCK_PROB = (0.0, 0.5, 0.8, 1.0, 1.0)
"""Chance per patch of a cluster of bigger blocks / slab pieces."""
OBJECTS_PER_PATCH = (0.0, 0.0, 0.25, 0.4, 0.45)
"""Expected number of real 3D pieces per patch of this level."""
EDGE_FADE = 1.5
"""Piles fade out over this distance (m) before the tile edge, so neighbouring
tiles meet without a wall (v2 had up to 33 cm walls at tile borders)."""
SPAWN_CLEAR = 2.0
"""Radius (m) around the tile centre kept lightly rough and free of big things."""

# --- skill tiles (Stage 2b v2, docs/design_skill_curriculum.md) ---------------
# The same builder makes single-skill tiles by switching its parts on and off.
# "mixed" is the original generator, unchanged (the final exam).


@dataclass(frozen=True)
class Skill:
  mound_level_cap: int = MAX_LEVEL
  """Mounds never taller than this level's MOUND_H (1 = gentle ground only)."""
  mound_radius: tuple[float, ...] | None = None
  """Per level: pile radius / pile height (smaller = steeper). None = 3.0-4.2."""
  floor: str = "full"  # "full" debris floor | "grit" (fine, low chunks only)
  floor_level_cap: int = MAX_LEVEL
  block_prob: tuple[float, ...] = BLOCK_PROB
  block_cap: tuple[float, ...] = STEP_CAP
  objects_per_patch: tuple[float, ...] = OBJECTS_PER_PATCH
  all_kinds: bool = False
  """Pipes, slabs, chunks and beams (and columns from level 3) at every level."""


NO_BLOCKS = (0.0,) * 5
NO_OBJECTS = (0.0,) * 5
SKILLS: dict[str, Skill] = {
  "mixed": Skill(),
  # dense, lumpy debris floor on gentle ground
  "rough": Skill(mound_level_cap=1, block_prob=NO_BLOCKS, objects_per_patch=NO_OBJECTS),
  # piles up and down, steeper and taller per level; fine grit, nothing else
  "slopes": Skill(mound_radius=(6.0, 5.0, 4.2, 3.6, 3.0), floor="grit",
                  block_prob=NO_BLOCKS, objects_per_patch=NO_OBJECTS),
  # step-ups and step-downs onto blocks and slabs lying on gentle ground
  "steps": Skill(mound_level_cap=1, floor="grit", block_prob=(0.6, 0.8, 1.0, 1.0, 1.0),
                 block_cap=(0.05, 0.10, 0.15, 0.19, 0.23), objects_per_patch=NO_OBJECTS),
  # real 3D pieces on level-1 ground: ~2 -> ~20 per tile
  "objects": Skill(mound_level_cap=1, floor_level_cap=1, block_prob=NO_BLOCKS,
                   objects_per_patch=(0.05, 0.14, 0.25, 0.36, 0.48), all_kinds=True),
}


CONCRETE = ((0.56, 0.55, 0.52), (0.48, 0.47, 0.45), (0.62, 0.60, 0.56), (0.42, 0.41, 0.40))
RUST = ((0.45, 0.30, 0.20), (0.36, 0.27, 0.22))


def _patch_levels(level: int, n: int, rng: np.random.Generator,
                  p_level: float, p_below: float) -> np.ndarray:
  if level == 0:
    return np.zeros((n, n), dtype=int)
  r = rng.random((n, n))
  easier = rng.integers(0, max(level - 2, 0) + 1, size=(n, n))
  return np.where(r < p_level, level, np.where(r < p_level + p_below, level - 1, easier))


def _quat(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> tuple[float, ...]:
  """Yaw about world z, then pitch about the new y, then roll about the new x."""
  q = np.zeros(4)
  mujoco.mju_euler2Quat(q, np.array([yaw, pitch, roll], dtype=float), "zyx")
  return tuple(float(v) for v in q)


@dataclass
class Piece:
  """A real 3D rubble piece (tile-local coordinates, metres)."""
  kind: str  # "box" | "cylinder" | "chunk"
  pos: tuple[float, float, float]
  quat: tuple[float, ...]
  size: tuple[float, float, float] = (0.0, 0.0, 0.0)
  verts: np.ndarray | None = None
  rgb: tuple[float, ...] = (0.5, 0.5, 0.5)


@dataclass
class RubbleTile:
  heights: np.ndarray  # [x, y] metres; tile edges at 0, like every other tile
  patch_levels: np.ndarray
  pieces: list[Piece] = field(default_factory=list)
  spawn_z: float = 0.0  # ground height at the spawn spot (tile centre)


class _Builder:
  def __init__(self, level: int, size: float, rng: np.random.Generator, res: float,
               patch: float, p_level: float, p_below: float, skill: Skill | None = None):
    self.size, self.res, self.rng, self.patch = size, res, rng, patch
    self.skill = skill or SKILLS["mixed"]
    n = int(round(size / res))
    self.n = n
    coords = (np.arange(n) + 0.5) * res
    self.X, self.Y = np.meshgrid(coords, coords, indexing="ij")
    self.levels = _patch_levels(level, int(round(size / patch)), rng, p_level, p_below)
    self.r_centre = np.hypot(self.X - size / 2, self.Y - size / 2)
    self.base = np.zeros((n, n))  # pile surface (mounds only)
    self.h = np.zeros((n, n))  # pile + everything lying on it
    self.pieces: list[Piece] = []

  def lv(self, x: float, y: float) -> int:
    k = self.levels.shape[0]
    return int(self.levels[min(int(x / self.patch), k - 1), min(int(y / self.patch), k - 1)])

  def near_spawn(self, x: float, y: float, extra: float = 0.0) -> bool:
    return np.hypot(x - self.size / 2, y - self.size / 2) < SPAWN_CLEAR + extra

  def ground(self, x: float, y: float) -> float:
    i = min(max(int(x / self.res), 0), self.n - 1)
    j = min(max(int(y / self.res), 0), self.n - 1)
    return float(self.base[i, j])

  def _win(self, cx, cy, radius):
    r, n = self.res, self.n
    i0, i1 = max(int((cx - radius) / r), 0), min(int((cx + radius) / r) + 1, n)
    j0, j1 = max(int((cy - radius) / r), 0), min(int((cy + radius) / r) + 1, n)
    return (slice(i0, i1), slice(j0, j1)), self.X[i0:i1, j0:j1] - cx, self.Y[i0:i1, j0:j1] - cy

  # --- layer 1: heightfield ---------------------------------------------------

  def mounds(self, level: int):
    rng = self.rng
    pile = np.zeros_like(self.h)
    for _ in range(MOUNDS_PER_TILE[level]):
      x, y = rng.uniform(1.0, self.size - 1.0, 2)
      lv = min(self.lv(x, y), self.skill.mound_level_cap)
      hgt = rng.uniform(*MOUND_H[lv])
      f = self.skill.mound_radius
      factor = rng.uniform(3.0, 4.2) if f is None else f[lv] * rng.uniform(0.9, 1.1)
      rad = max(hgt * factor, 1.2)  # radius >= 3 x height keeps slopes below ~30 deg
      d = np.hypot(self.X - x, self.Y - y) / rad
      pile = np.maximum(pile, hgt * np.clip(1 - d**2, 0, None) ** 1.5)
    wave = ndimage.gaussian_filter(rng.normal(size=self.h.shape), sigma=20)
    wave *= 0.04 * (1 + level) / max(float(np.abs(wave).max()), 1e-6)
    edge = np.minimum.reduce([self.X, self.Y, self.size - self.X, self.size - self.Y])
    t = np.clip(edge / EDGE_FADE, 0, 1)
    surface = (pile + wave) * (t * t * (3 - 2 * t))  # smooth fade towards the tile edge
    # Spawn spot: a small level area ON TOP of the pile (not a pit dug into it):
    # flat within 0.8 m of the centre, blending back into the pile by 3.8 m.
    c = self.n // 2
    s = np.clip((self.r_centre - 0.8) / 3.0, 0, 1)
    s = s * s * (3 - 2 * s)
    self.base = surface[c, c] + (surface - surface[c, c]) * s
    self.h = self.base.copy()

  def _drape(self, cx, cy, half_u, half_v, yaw, height):
    """Block lying on the pile: its top follows the pile surface, `height`
    above it (plus a slight tilt), so its edges are steps of about `height`."""
    win, dx, dy = self._win(cx, cy, np.hypot(half_u, half_v))
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = dx * c + dy * s, -dx * s + dy * c
    m = (np.abs(u) <= half_u) & (np.abs(v) <= half_v)
    if not m.any():
      return
    tilt = self.rng.uniform(-0.08, 0.08) * u + self.rng.uniform(-0.08, 0.08) * v
    top = self.base[win] + height + np.clip(tilt, -0.3 * height, 0.3 * height)
    sub = self.h[win]
    sub[m] = np.maximum(sub[m], top[m])

  def floor_debris(self):
    rng = self.rng
    dmax = max(FLOOR_DENSITY)
    n = int(self.size**2 * dmax)
    for x, y in zip(rng.uniform(0, self.size, n), rng.uniform(0, self.size, n)):
      lvl = min(self.lv(x, y), self.skill.floor_level_cap)
      grit = self.skill.floor == "grit"
      if rng.random() > (2.0 if grit else FLOOR_DENSITY[lvl]) / dmax:
        continue
      hr = (0.01, 0.025) if grit or self.near_spawn(x, y, -0.8) else FLOOR_CHUNK_H[lvl]
      self._drape(x, y, rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.12),
                  rng.uniform(0, np.pi), rng.uniform(*hr))
    self.h += rng.uniform(0, 0.01, self.h.shape)  # grit

  def blocks(self):
    rng, p = self.rng, self.patch
    k = self.levels.shape[0]
    for a in range(k):
      for b in range(k):
        lvl = int(self.levels[a, b])
        if rng.random() > self.skill.block_prob[lvl]:
          continue
        for _ in range(rng.integers(1, 3 + lvl)):
          x, y = a * p + rng.uniform(0.2, p - 0.2), b * p + rng.uniform(0.2, p - 0.2)
          if self.near_spawn(x, y):
            continue
          big = rng.random() < 0.35
          hu = rng.uniform(0.3, 0.7) if big else rng.uniform(0.08, 0.25)
          hv = rng.uniform(0.2, 0.5) if big else rng.uniform(0.06, 0.2)
          self._drape(x, y, hu, hv, rng.uniform(0, np.pi),
                      rng.uniform(0.5, 0.8) * self.skill.block_cap[lvl])

  # --- layer 2: real 3D pieces --------------------------------------------------

  def pieces_3d(self):
    rng, p = self.rng, self.patch
    k = self.levels.shape[0]
    for a in range(k):
      for b in range(k):
        lvl = int(self.levels[a, b])
        lam = self.skill.objects_per_patch[lvl]
        for _ in range(rng.poisson(lam) if lam > 0 else 0):
          x, y = a * p + rng.uniform(0.3, p - 0.3), b * p + rng.uniform(0.3, p - 0.3)
          if self.near_spawn(x, y, 0.5):
            continue
          kinds = ["pipe", "slab", "chunk"] + (["beam"] if lvl >= 3 or self.skill.all_kinds else [])
          getattr(self, f"_p_{kinds[rng.integers(len(kinds))]}")(x, y, lvl)

  def _rgb(self, table):
    base = np.array(table[self.rng.integers(len(table))])
    shade = self.rng.uniform(0.9, 1.1)  # brightness only, so greys stay grey
    return tuple(float(v) for v in np.clip(base * shade, 0, 1))

  def _p_pipe(self, x, y, lvl):
    """Pipe (thin, rusty) or column (thick, concrete) lying half-buried."""
    rng, cap = self.rng, STEP_CAP[lvl]
    column = (lvl >= 4 or (self.skill.all_kinds and lvl >= 3)) and rng.random() < 0.5
    r = rng.uniform(0.12, 0.2) if column else rng.uniform(0.04, 0.08)
    exposed = min(2 * r, cap * rng.uniform(0.6, 1.0))
    z = self.ground(x, y) + exposed - r
    q = _quat(rng.uniform(0, np.pi), np.pi / 2)  # axis horizontal
    col = self._rgb(CONCRETE) if column else self._rgb(RUST)
    self.pieces.append(Piece("cylinder", (x, y, z), q, (r, rng.uniform(0.5, 1.4), 0.0), rgb=col))

  def _p_slab(self, x, y, lvl):
    """Broken slab leaning on the pile: one end buried, the other raised,
    leaving a small lean-to gap underneath. High edge <= the level's cap."""
    rng, cap = self.rng, STEP_CAP[lvl]
    hl, hw, ht = rng.uniform(0.4, 0.9), rng.uniform(0.3, 0.6), rng.uniform(0.03, 0.05)
    rise = max(cap * rng.uniform(0.6, 1.0) - 2 * ht, 0.01)
    pitch = float(np.arcsin(np.clip(rise / (2 * hl), 0, 0.5)))
    z = self.ground(x, y) + hl * np.sin(pitch)
    q = _quat(rng.uniform(0, 2 * np.pi), -pitch, rng.uniform(-0.04, 0.04))
    self.pieces.append(Piece("box", (x, y, z), q, (hl, hw, ht), rgb=self._rgb(CONCRETE)))

  def _p_beam(self, x, y, lvl):
    rng, cap = self.rng, STEP_CAP[lvl]
    hh = cap * rng.uniform(0.5, 0.9) / 2
    q = _quat(rng.uniform(0, np.pi), rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03))
    self.pieces.append(Piece("box", (x, y, self.ground(x, y) + hh * 0.85), q,
                             (rng.uniform(0.7, 1.5), rng.uniform(0.07, 0.12), hh),
                             rgb=self._rgb(CONCRETE)))

  def _p_chunk(self, x, y, lvl):
    """Irregular broken concrete lump (convex hull of random points)."""
    rng, cap = self.rng, STEP_CAP[lvl]
    sx, sy = rng.uniform(0.12, 0.35, 2)
    sz = rng.uniform(0.1, 0.25)
    pts = rng.normal(size=(14, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    pts *= rng.uniform(0.7, 1.0, (14, 1)) * np.array([sx, sy, sz])
    pts -= pts.mean(axis=0)
    z = self.ground(x, y) + cap * rng.uniform(0.6, 1.0) - pts[:, 2].max()
    self.pieces.append(Piece("chunk", (x, y, z), _quat(rng.uniform(0, 2 * np.pi)), verts=pts,
                             rgb=self._rgb(CONCRETE)))


def build_rubble(level: int, size: float, rng: np.random.Generator, res: float = 0.05,
                 patch: float = 2.0, p_level: float = 0.5, p_below: float = 0.2,
                 objects: bool = True, border: float = 0.3, skill: str = "mixed") -> RubbleTile:
  b = _Builder(level, size, rng, res, patch, p_level, p_below, SKILLS[skill])
  b.mounds(level)
  b.floor_debris()
  b.blocks()
  if objects:
    b.pieces_3d()
  # blend the tile edge down to the flat border around the grid
  edge = np.minimum.reduce([b.X, b.Y, size - b.X, size - b.Y])
  b.h *= np.clip(edge / max(border, 1e-6), 0, 1)
  # Heights are NOT shifted: every tile's edge is at 0, so neighbouring tiles
  # meet without a ledge. The spawn spot's height becomes the tile origin's z
  # (shifting tiles to put the spawn at 0 made ledges of up to 1.2 m).
  c = b.n // 2
  spawn_z = float(b.h[c - 2:c + 3, c - 2:c + 3].max())
  return RubbleTile(b.h, b.levels, b.pieces, spawn_z)


def rubble_heights(level: int, size: float, rng: np.random.Generator, **kw):
  """Heights and patch levels only (for statistics)."""
  t = build_rubble(level, size, rng, **kw)
  return t.heights, t.patch_levels


def concrete_texture(spec: mujoco.MjSpec, h: np.ndarray, uid: str, rng: np.random.Generator,
                     size: int = 256) -> str:
  """Dusty grey concrete: lighter on raised pieces, darker in hollows, speckled."""
  hz = ndimage.zoom(h, (size / h.shape[0], size / h.shape[1]), order=1)
  rel = (hz - ndimage.uniform_filter(hz, 9)) / 0.05
  shade = 0.50 + 0.07 * np.tanh(rel) + rng.normal(0, 0.03, hz.shape)
  shade += 0.12 * ndimage.gaussian_filter(rng.normal(size=hz.shape), 6)
  rgb = np.stack([shade * 1.03, shade, shade * 0.94], -1)
  data = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
  data = np.flipud(np.transpose(data, (1, 0, 2)))  # texture rows along y, top first
  tex = spec.add_texture(name=f"rubble_tex_{uid}", type=mujoco.mjtTexture.mjTEXTURE_2D,
                         width=size, height=size)
  tex.data = np.ascontiguousarray(data).tobytes()
  mat = spec.add_material(name=f"rubble_mat_{uid}")
  mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
  return mat.name


@dataclass(kw_only=True)
class RubbleTerrainCfg(SubTerrainCfg):
  """Rubble tile. The row's difficulty (0..1) maps to level 0..max_level."""

  max_level: int = MAX_LEVEL
  horizontal_scale: float = 0.05
  vertical_scale: float = 0.005
  patch_size: float = 2.0
  p_level: float = 0.5
  p_below: float = 0.2
  objects: bool = True
  """Add the real 3D pieces (pipes, slabs, beams, chunks)."""
  skill: str = "mixed"
  """Which skill this tile trains (SKILLS); "mixed" = the original generator."""
  row_plan: tuple[tuple[int, float, float], ...] | None = None
  """Optional (level, p_level, p_below) per terrain row, for in-between levels.
  "Level 3.5" = a level-4 tile with only 25% level-4 patches (45% level 3,
  rest easier): same pieces and look, but fewer of the hardest spots. None =
  rows map evenly onto levels 0..max_level with this cfg's p_level/p_below."""

  def function(self, difficulty: float, spec: mujoco.MjSpec,
               rng: np.random.Generator) -> TerrainOutput:
    if self.row_plan is not None:
      level, p_level, p_below = self.row_plan[int(round(difficulty * (len(self.row_plan) - 1)))]
    else:
      level, p_level, p_below = int(round(difficulty * self.max_level)), self.p_level, self.p_below
    assert abs(self.size[0] - self.size[1]) < 1e-6, "rubble tiles must be square"
    tile = build_rubble(level, self.size[0], rng, self.horizontal_scale, self.patch_size,
                        p_level, p_below, self.objects, skill=self.skill)
    h = tile.heights
    low = float(h.min())
    units = np.rint((h - low) / self.vertical_scale).astype(np.int32)
    units = np.ascontiguousarray(units.T)  # MuJoCo hfields: rows along y
    top = max(int(units.max()), 1)

    uid = uuid.uuid4().hex
    body = spec.body("terrain")
    hf = spec.add_hfield(
      name=f"rubble_{uid}",
      size=[self.size[0] / 2, self.size[1] / 2, top * self.vertical_scale, 0.2],
      nrow=units.shape[0], ncol=units.shape[1],
      userdata=(units / top).flatten().astype(np.float32).tolist(),
    )
    material = concrete_texture(spec, h, uid, rng)
    geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=hf.name,
                         pos=[self.size[0] / 2, self.size[1] / 2, low], material=material)
    geoms = [TerrainGeometry(geom=geom, hfield=hf)]

    for k, pc in enumerate(tile.pieces):
      kw = dict(pos=list(pc.pos), quat=list(pc.quat), rgba=[*pc.rgb, 1.0])
      if pc.kind == "box":
        g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(pc.size), **kw)
      elif pc.kind == "cylinder":
        g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=list(pc.size), **kw)
      else:
        assert pc.verts is not None
        m = spec.add_mesh(name=f"chunk_{uid}_{k}", uservert=pc.verts.flatten().tolist())
        g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=m.name, **kw)
      geoms.append(TerrainGeometry(geom=g))

    origin = np.array([self.size[0] / 2, self.size[1] / 2, tile.spawn_z])
    return TerrainOutput(origin=origin, geometries=geoms)
