"""Rescue Dog tasks.

mjlab imports this package at startup (via the `mjlab.tasks` entry point in
pyproject.toml). Each task subpackage imported here calls
`register_mjlab_task(...)`, which makes it show up in `uv run list-envs`.

Tasks: RescueDog-Goal-Easy-Go1 (Stage 1, A->B on easy terrain),
RescueDog-Route-Easy-Go1 (Stage 2a, waypoint routes on easy terrain).
"""

from . import goal_reach  # noqa: F401  (Stage 1: RescueDog-Goal-Easy-Go1)
from . import route  # noqa: F401  (Stage 2a: RescueDog-Route-Easy-Go1)
