"""Cost calculation from Walsh factors for conditionally accepted sections."""

from collections import Counter
from math import prod

import numpy as np


class TensorTooLarge(RuntimeError):
    """Dense Fourier tensor would exceed the pilot memory limit."""


def descendants(u):
    queue = [u]
    for v in queue:
        yield v
        queue.extend(v.children)


def scopes(u):
    # Each indicator is a GF(2) parity over visible detector indices.
    # The 4 masks of a CZ describe XI, ZI, IX, IZ at that location.
    for v in descendants(u):
        for tab in v.tab:
            yield tuple(
                int.from_bytes(tab[j].tobytes(), "little") & u.mask
                for j in (1, 2, 4, 8)
            )
        for row in v.ph:
            yield (int.from_bytes(row.tobytes(), "little") & u.mask,)


def factors(u, p):
    """Characteristic function of the visible syndrome, factored by fault location."""
    result = []
    for masks, count in Counter(scopes(u)).items():
        if not any(masks):
            continue
        axes = tuple(i for i in u.known if any((mask >> i) & 1 for mask in masks))
        b = np.indices((2,) * len(axes), dtype=np.uint8)
        active = np.zeros(b.shape[1:], dtype=bool)
        for mask in masks:
            if mask:
                ids = [j for j, i in enumerate(axes) if mask >> i & 1]
                active |= np.bitwise_xor.reduce(b[ids], axis=0).astype(bool)
        eigen = (1 - 2 * p) if len(masks) == 1 else (1 - 16 * p / 15)
        result.append((axes, np.where(active, eigen**count, 1.0)))
    return result


def multiply(fs, extra=()):
    axes = tuple(sorted(set(extra).union(*(a for a, _ in fs))))
    z = np.ones((2,) * len(axes))
    for a, v in fs:
        z *= v.reshape(tuple(2 if i in a else 1 for i in axes))
    return axes, z


def fresh_distribution(u, p, extra=(), weights=None):
    """Unconditional joint mass of (all child checks zero, new count = k)."""
    fs = factors(u, p)
    old = set(u.known) - set(u.ids) - set(extra)
    # Eliminate old Fourier bits by averaging. Eliminate small scopes first.
    while old:

        def score(i, fs=fs):
            return len(set().union(*(set(ax) for ax, _ in fs if i in ax))), i

        i = min(old, key=score)
        old.remove(i)
        group = [f for f in fs if i in f[0]]
        fs = [f for f in fs if i not in f[0]]
        if len(set().union(*(set(ax) for ax, _ in group))) > 23:
            if not extra and weights is None and len(u.ids) <= 22:
                from sliced import lookup

                return lookup(factors(u, p), u.ids)
            raise TensorTooLarge(("large elim", u.i, len(u.ids)))
        a, z = multiply(group, [i])
        fs.append((tuple(k for k in a if k != i), z.mean(axis=a.index(i))))
    if len(u.ids) > 22:
        raise TensorTooLarge(("large", u.i, len(u.ids)))
    keys, v = multiply(fs, u.ids)
    assert set(keys) == set(u.ids) | set(extra)
    # Inverse Walsh transform over only the newly measurable checks.
    for axis in range(len(keys)):
        tmp = np.moveaxis(v, axis, 0)
        a, b = tmp[0].copy(), tmp[1].copy()
        tmp[0] = (a + b) / 2
        tmp[1] = (a - b) / 2
    assert v.min() > -1.0e-12
    if extra:
        assert list(keys) == list(extra) + list(u.ids)
        a = np.bitwise_count(np.arange(2 ** len(extra), dtype=np.uint64))
        b = np.bitwise_count(np.arange(2 ** len(u.ids), dtype=np.uint64))
        z = np.zeros((len(extra) + 1, len(u.ids) + 1))
        np.add.at(z, (a[:, None], b[None, :]), v.clip(min=0).reshape(len(a), len(b)))
        return z
    if weights is not None:
        assert len(keys) == len(weights)
        ix = np.arange(v.size, dtype=np.uint64)
        pop = sum(
            (w * ((ix >> (len(keys) - 1 - j)) & 1) for j, w in enumerate(weights)),
            np.zeros(v.size, np.uint64),
        )
        return np.bincount(
            pop.astype(int), weights=v.clip(min=0).ravel(), minlength=sum(weights) + 1
        )
    pop = np.bitwise_count(np.arange(v.size, dtype=np.uint64))
    return np.bincount(pop, weights=v.clip(min=0).ravel(), minlength=len(keys) + 1)


class Costs:
    def __init__(self, m):
        self.m = m
        self.pzero = {}
        self.dist = {}
        self.attempt = {}
        self.zero = {}
        self.histograms = []

    def prepare(self, u):
        if u in self.zero:
            return
        for v in u.children:
            self.prepare(v)
        prior = prod(self.pzero[v] for v in u.children)
        from offline import saved
        raw = saved(self.m, u)
        if raw is None:
            raw = fresh_distribution(u, self.m.p)
        assert abs(raw.sum() / prior - 1) < 2e-10, (u.i, prior, raw.sum())
        self.pzero[u] = float(raw[0])
        self.dist[u] = raw / prior
        self.attempt[u] = (
            sum(self.zero[v] for v in u.children) if u.children else len(u.S)
        )
        self.zero[u] = self.attempt[u] / self.dist[u][0]
