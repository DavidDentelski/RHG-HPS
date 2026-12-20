"""Sparse independent Pauli faults with local, recursive rejection."""

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
RULES = json.loads((DATA / "policies.json").read_text())


def weight(u, W):
    # The mask contains all and only the fully measured checks in this subtree.
    return sum(
        (np.bitwise_count(W[:, i] & mask) for i, mask in u.words), np.zeros(len(W), dtype=np.uint16)
    )


def fill(rng, u, W, P):
    """Skip clean locations by geometric gaps, choose each nonidentity Pauli uniformly."""
    if not P:
        return
    for tab in (u.tab, u.ph):
        if not len(tab):
            continue
        tot = len(tab) * len(W)
        offset = -1
        avg = tot * P
        while offset + 1 < tot:
            length = max(24, int(avg + 5 * avg**0.5))
            a = offset + rng.geometric(P, length).cumsum()
            offset = a[-1]
            ix, p = divmod(a[a < tot], len(tab))
            v = tab[p, rng.integers(1, 16, len(ix))] if tab.ndim == 3 else tab[p]
            np.bitwise_xor.at(W, ix, v)
            if offset >= tot:
                break
            avg = (tot - offset) * P


def accept(u, W, rng, policy):
    k, t = policy[u.stage % 6]
    h = weight(u, W)
    return (h <= k) if t == 1 else (h < k) | ((h == k) & (rng.random(len(h)) < t))


def build(m, root, n, rng, policy):
    """Resample rejected rows recursively and charge every child attempt.
    Only the visible count is passed to the tie test. No terminal data enter it.
    """

    def take(u, n):
        sub = np.zeros((n, m.nw), np.uint64)
        paid = np.zeros(n, np.int64)
        pending = np.arange(n)
        attempts = 0
        while len(pending):
            attempts += 1
            if attempts > 100000:
                raise RuntimeError("Excessive rejections. Inspect the rate and PS policy.")
            size = len(pending)
            V = np.zeros((size, m.nw), np.uint64)
            if u.children:
                cost = np.zeros(size, np.int64)
                for v in u.children:
                    w, q = take(v, size)
                    V ^= w
                    cost += q
            else:
                cost = len(u.S)
            fill(rng, u, V, m.p)
            paid[pending] += cost
            if not u.known:
                sub[pending] = V
                break
            keep = accept(u, V, rng, policy)
            sub[pending[keep]] = V[keep]
            pending = pending[~keep]
        return sub, paid

    return take(root, n)


def partition(m):
    """Subtrees can be redrawn independently. All remaining gates are irrevocable."""
    if m.mono:
        return (), [m.root]
    if m.T == 4:
        return (m.root,), []
    roots = []
    for segment in (0, 1):
        row = m.levels[segment, 2]
        # Preserve the historical d=7 RNG traversal. Independent section draws
        # can be evaluated in any order under ideal storage.
        indices = (4, 2, 5, 3, 0, 1) if m.d == 7 else range(len(row))
        roots.extend(row[k] for k in indices)
    inside = set(roots)
    for u in reversed(m.nodes):
        if u in inside:
            inside.update(u.children)
    joins = [u for u in m.nodes if u not in inside]
    assert all(u.children for u in joins)
    assert sum(len(v.S) for v in roots) == len(m.Q)
    assert set().union(*(u.S for u in roots)) == m.Q
    return roots, joins


def sample(m, n, seed):
    """One paired X/Z experiment per row. No caps or join syndromes in PS."""
    rng = np.random.default_rng(seed)
    W = np.zeros((n, m.nw), np.uint64)
    q = np.full(n, len(m.Q) if m.mono else 0, np.int64)
    roots, joins = partition(m)
    for u in roots:
        v, cost = build(m, u, n, rng, RULES[f"{m.T}-{m.d}"])
        W ^= v
        q += cost
    for u in joins + [m.tail]:
        fill(rng, u, W, m.p)
    assert np.all(q >= len(m.Q))
    return W, q
