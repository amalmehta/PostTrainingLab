"""Wall layouts no training maze has: same grid, pieces and rules, new shapes.

Every training maze is split by one straight wall with one door. These aren't:

  room       a closed room in one corner, with a door in its side
  crooked    a dividing wall that steps sideways partway along
  two_doors  a straight wall with two doors; one key opens both

Loose walls are as dense as in training, so only the layout changes.
"""
import numpy as np

from .env import DISTS, DOOR, EMPTY, GOAL, KEY, SIZE, WALL, expert_path

LAYOUTS = ["room", "crooked", "two_doors"]
IN = range(1, SIZE - 1)


def looks_like_training(g):
    """One straight wall across the inside, with exactly one door in it."""
    lines = [g[i, 1:-1] for i in range(2, SIZE - 2)] + [g[1:-1, i] for i in range(2, SIZE - 2)]
    return any((ln == DOOR).sum() == 1 and (ln == WALL).sum() == len(ln) - 1 for ln in lines) and (g == DOOR).sum() == 1


def _room(rng):
    """Returns (wall cells, door cells, cells inside)."""
    while True:
        h, w = rng.integers(1, 4, 2)
        if h * w >= 2:
            break
    inside = {(r, c) for r in range(1, h + 1) for c in range(1, w + 1)}
    side = [(h + 1, c) for c in range(1, w + 1)] + [(r, w + 1) for r in range(1, h + 1)]
    walls = side + [(h + 1, w + 1)]
    door = side[rng.integers(len(side))]
    fr, fc = rng.random(2) < 0.5      # which corner

    def flip(p):
        return (SIZE - 1 - p[0] if fr else p[0], SIZE - 1 - p[1] if fc else p[1])
    return [flip(p) for p in walls], [flip(door)], {flip(p) for p in inside}


def _wall(rng, crooked):
    a = int(rng.integers(2, SIZE - 2))
    line = {i: a for i in IN}
    if crooked:
        b = int(rng.choice([x for x in (a - 1, a + 1) if 2 <= x <= SIZE - 3]))
        k = int(rng.integers(2, SIZE - 1))      # where it steps
        line = {i: a if i < k else b for i in IN}
    doors = [int(i) for i in rng.choice(list(IN), 1 if crooked else 2, replace=False)]
    walls = list(line.items())
    inside = {(i, j) for i in IN for j in range(1, line[i])}
    door = [(i, line[i]) for i in doors]
    if rng.random() < 0.5:      # upright or lying down
        walls, door, inside = [p[::-1] for p in walls], [p[::-1] for p in door], {p[::-1] for p in inside}
    return walls, door, inside


def make_layout(rng, kind):
    """One solvable level: (grid, agent), in the same form as env.make_level."""
    lo, hi = DISTS["train"]["wall_density"]
    while True:
        g = np.zeros((SIZE, SIZE), dtype=np.int8)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WALL
        walls, doors, inside = _room(rng) if kind == "room" else _wall(rng, kind == "crooked")
        for p in walls:
            g[p] = WALL
        for p in doors:
            g[p] = DOOR
        density = rng.uniform(lo, hi)
        for r in IN:
            for c in IN:
                if g[r, c] == EMPTY and rng.random() < density:
                    g[r, c] = WALL
        here = rng.random() < 0.5
        free = [(r, c) for r in IN for c in IN if g[r, c] == EMPTY]
        mine = [p for p in free if (p in inside) == here]
        theirs = [p for p in free if (p in inside) != here]
        if len(mine) < 2 or not theirs:
            continue
        ia, ik = rng.choice(len(mine), 2, replace=False)
        g[mine[ik]] = KEY
        g[theirs[int(rng.integers(len(theirs)))]] = GOAL
        if not looks_like_training(g) and expert_path(g, mine[ia]) is not None:
            return g, mine[ia]


def make_layouts(n, seed, kind):
    """n different levels."""
    rng, seen, out = np.random.default_rng(seed), set(), []
    while len(out) < n:
        g, a = make_layout(rng, kind)
        k = (g.tobytes(), a)
        if k not in seen:
            seen.add(k)
            out.append((g, a))
    return out
