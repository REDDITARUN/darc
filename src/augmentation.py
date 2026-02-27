"""Geometric and color augmentation for ARC grids.

Augmentations:
  - 8 geometric transforms (4 rotations x {identity, horizontal flip})
  - N seeded color permutations (bijective remapping of 0-9)

Every transform is applied *consistently* to all grids in a task (train demos
+ test pairs) so that the logical relationship is preserved.
"""

from __future__ import annotations

import copy
from itertools import product
from typing import Iterator

import numpy as np


# ---------------------------------------------------------------------------
# Geometric transforms
# ---------------------------------------------------------------------------

def _rotate_grid(grid: list[list[int]], k: int) -> list[list[int]]:
    """Rotate *grid* by k*90 degrees counter-clockwise."""
    return np.rot90(np.array(grid, dtype=np.int8), k=k).tolist()


def _flip_grid(grid: list[list[int]]) -> list[list[int]]:
    """Flip *grid* horizontally (left-right)."""
    return np.fliplr(np.array(grid, dtype=np.int8)).tolist()


GEOMETRIC_TRANSFORMS: list[tuple[int, bool]] = list(product(range(4), [False, True]))
# [(0,False), (0,True), (1,False), (1,True), (2,False), (2,True), (3,False), (3,True)]


def apply_geometric(grid: list[list[int]], rotation_k: int, flip: bool) -> list[list[int]]:
    g = grid
    if flip:
        g = _flip_grid(g)
    if rotation_k:
        g = _rotate_grid(g, rotation_k)
    return g


# ---------------------------------------------------------------------------
# Color permutations
# ---------------------------------------------------------------------------

def generate_color_permutations(n: int, seed: int = 42) -> list[dict[int, int]]:
    """Return *n* distinct bijective color mappings (0-9 -> 0-9).

    The identity mapping is always the first element.
    """
    rng = np.random.default_rng(seed)
    colors = list(range(10))
    perms: list[dict[int, int]] = [dict(zip(colors, colors))]  # identity
    seen = {tuple(colors)}

    while len(perms) < n:
        p = rng.permutation(10).tolist()
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            perms.append(dict(zip(colors, p)))
    return perms


def apply_color_perm(grid: list[list[int]], perm: dict[int, int]) -> list[list[int]]:
    return [[perm[cell] for cell in row] for row in grid]


# ---------------------------------------------------------------------------
# Full task augmentation
# ---------------------------------------------------------------------------

def _transform_pair(pair: dict, rotation_k: int, flip: bool, color_perm: dict[int, int]) -> dict:
    new = {}
    new["input"] = apply_color_perm(apply_geometric(pair["input"], rotation_k, flip), color_perm)
    if "output" in pair:
        new["output"] = apply_color_perm(apply_geometric(pair["output"], rotation_k, flip), color_perm)
    return new


def augment_task(
    task: dict,
    n_color_perms: int,
    seed: int = 42,
) -> Iterator[dict]:
    """Yield augmented copies of *task*.

    Total yields = 8 (geometric) x n_color_perms.
    """
    color_perms = generate_color_permutations(n_color_perms, seed=seed)

    for rotation_k, flip in GEOMETRIC_TRANSFORMS:
        for cperm in color_perms:
            augmented = {
                "train": [_transform_pair(p, rotation_k, flip, cperm) for p in task["train"]],
                "test": [_transform_pair(p, rotation_k, flip, cperm) for p in task["test"]],
            }
            yield augmented
