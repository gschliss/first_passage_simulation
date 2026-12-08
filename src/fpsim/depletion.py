"""Receptor depletion: the slow variable of the gradient runs (L133).

A *state* is an ``(n_sites, n_per_cell)`` boolean array saying which receptors can still
capture. It indexes the shared unrotated receptor pattern, so a state is only meaningful
alongside a **fixed receptor layout** (one ``layout_seed``): receptor ``j`` on cell ``c``
only has a fixed position while the cell's rotation is fixed.

The scheme is two-timescale. Within one dose batch the state is frozen and molecules are
simulated to completion against it; between batches the state is updated from that batch's
captures. Only a *capture* consumes a receptor (the user's choice, 2026-12-07): the
non-signalling finds of a multi-find rule leave the receptor available.

Each simulated walker stands for ``weight`` real molecules, so one simulated capture on a
cell consumes ``weight`` receptors there -- the one that actually captured, plus
``weight - 1`` more drawn at random from that cell's remaining available receptors, since
the real molecules it stands for would have hit a random sample of them. Fractional
totals are rounded stochastically, so the expected consumption is exact.

Recovery is memoryless: with a recycling rate ``k_rec`` and a batch spanning ``dt``, every
depleted receptor comes back independently with probability ``1 - exp(-k_rec * dt)``.
``k_rec = 0`` (the default) is permanent depletion, in which the state depends only on the
cumulative dose and not on the rate it arrived at.
"""

from __future__ import annotations

import hashlib

import numpy as np


def new_state(n_sites: int, n_per_cell: int) -> np.ndarray:
    """A fresh state: every receptor available."""
    return np.ones((n_sites, n_per_cell), dtype=np.bool_)


def state_hash(available: np.ndarray) -> str:
    """Content hash of a state, for ``Config.receptors.availability_hash``.

    An all-available state hashes to "", the sentinel that keeps a run's config hash equal
    to the same run without depletion.
    """
    if available.all():
        return ""
    packed = np.packbits(available.reshape(-1))
    h = hashlib.sha256(packed.tobytes())
    h.update(str(available.shape).encode())
    return h.hexdigest()[:12]


def save_state(path, available: np.ndarray) -> None:
    np.savez_compressed(path, available=available)


def load_state(path) -> np.ndarray:
    with np.load(path) as z:
        return np.ascontiguousarray(z["available"], dtype=np.bool_)


def stochastic_round(x: float, rng: np.random.Generator) -> int:
    """Round down, then up with probability equal to the remainder."""
    lo = int(np.floor(x))
    return lo + int(rng.random() < x - lo)


def consume(available: np.ndarray, cells: np.ndarray, receptor_ids: np.ndarray,
            weight: float, rng: np.random.Generator) -> dict[int, int]:
    """Deplete receptors for one batch's captures, in place.

    ``cells`` and ``receptor_ids`` are the capturing cell (site index) and receptor index of
    every *captured* molecule in the batch. Returns {site index: receptors consumed}.
    """
    if len(cells) != len(receptor_ids):
        raise ValueError("cells and receptor_ids must be the same length")
    if weight <= 0:
        raise ValueError("weight must be positive")
    consumed: dict[int, int] = {}
    cells = np.asarray(cells, dtype=np.int64)
    receptor_ids = np.asarray(receptor_ids, dtype=np.int64)
    for cell in np.unique(cells):
        on_cell = receptor_ids[cells == cell]
        want = stochastic_round(weight * len(on_cell), rng)
        if want <= 0:
            continue
        row = available[cell]
        # The receptors that actually captured go first; they are certainly consumed.
        hit = np.unique(on_cell[row[on_cell]])
        take = hit[:want]
        row[take] = False
        short = want - len(take)
        if short > 0:
            rest = np.flatnonzero(row)
            if len(rest) > short:
                rest = rng.choice(rest, size=short, replace=False)
            row[rest] = False
            short -= len(rest)
        consumed[int(cell)] = want - max(short, 0)
    return consumed


def recycle(available: np.ndarray, k_rec: float, dt: float, cells: np.ndarray,
            rng: np.random.Generator) -> int:
    """Restore depleted receptors on ``cells`` after a batch spanning ``dt`` seconds.

    Memoryless recovery at rate ``k_rec``; returns how many came back. ``k_rec = 0`` is a
    no-op (permanent depletion).
    """
    if k_rec <= 0 or dt <= 0:
        return 0
    p = -np.expm1(-k_rec * dt)
    back = 0
    for cell in cells:
        row = available[cell]
        dead = np.flatnonzero(~row)
        if not len(dead):
            continue
        revive = dead[rng.random(len(dead)) < p]
        row[revive] = True
        back += len(revive)
    return back


def by_ring(available: np.ndarray, cells: np.ndarray, ring: np.ndarray) -> dict[int, float]:
    """Mean available fraction per ring, over the cells that carry receptors."""
    out = {}
    for r in np.unique(ring[cells]):
        rows = available[cells[ring[cells] == r]]
        out[int(r)] = float(rows.mean())
    return out
