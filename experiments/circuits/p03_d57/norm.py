"""Rank all possible local count pairs using conditional mean counts."""

from math import prod
import numpy as np
from budget import fresh_distribution


def normalized(m, C, add, priority):
    keys = set()
    lookup = {}
    for u in add:
        if not hasattr(u, "joint"):
            n = len(u.ids) + 1
            raw = fresh_distribution(
                u, m.p, weights=[1 + n * (m.det[i][2] % 2) for i in u.ids]
            )
            pr = raw / prod(C.pzero[v] for v in u.children)
            a = np.arange(len(pr))
            z = a // n
            x = a % n - z
            assert abs(pr.sum() - 1) < 1e-9 and not np.any((x < 0) & (pr > 1e-11))
            u.joint = (x, z, pr)
        x, z, pr = u.joint
        mx = float(pr @ x)
        mz = float(pr @ z)
        high = set(priority(u))
        ids = [[i for i in u.ids if m.det[i][2] % 2 == bit] for bit in (0, 1)]
        assert all(not (set(ii) & high) or set(ii) <= high for ii in ids)
        w = [2 if set(ii) & high else 1 for ii in ids]
        a = w[0] / mx if ids[0] else 0.0
        b = w[1] / mz if ids[1] else 0.0
        values = np.round(
            a * np.arange(len(ids[0]) + 1)[:, None]
            + b * np.arange(len(ids[1]) + 1)[None, :],
            9,
        )
        keys.update(values.ravel())
        lookup[u] = (ids, values, mx, mz, w)
    order = {v: i for i, v in enumerate(sorted(keys))}
    out = {}
    maps = {}
    for u in add:
        ids, v, mx, mz, w = lookup[u]
        rank = np.vectorize(order.get, otypes=[int])(v)
        x, z, pr = u.joint
        good = (x >= 0) & (x < len(rank)) & (z < rank.shape[1])
        assert pr[~good].sum() < 1e-9
        out[u] = np.bincount(
            rank[x[good], z[good]], weights=pr[good], minlength=len(order)
        )
        maps[u] = dict(x=ids[0], z=ids[1], rank=rank.tolist(), mu=[mx, mz], weights=w)
    return out, maps


def score(u, W, cut):
    if len(cut) > 2 and isinstance(cut[2], dict):
        z = cut[2]

        def pop(ii):
            return sum(
                (((W[:, i // 64] >> (i % 64)) & 1).astype(np.uint16) for i in ii),
                np.zeros(len(W), np.uint16),
            )

        return np.array(z["rank"])[pop(z["x"]), pop(z["z"])]
    from sample import weight

    h = weight(u, W)
    if len(cut) > 2:
        for i in cut[2]:
            h += ((W[:, i // 64] >> (i % 64)) & 1).astype(np.uint16)
    return h
