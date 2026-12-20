"""Local joint simulation with common proposals across compatible policies."""

import numpy as np
from norm import score
from sample import build as base_build, fill
from budget import descendants

from types import SimpleNamespace
from copy import copy


def compress(m, u, cuts):
    seq = list(descendants(u))
    use = np.zeros(m.nw, bool)
    for v in seq:
        for tab in (v.tab, v.ph):
            use |= tab.reshape(-1, m.nw).any(axis=0)
    cols = np.where(use)[0]
    imap = {int(a): i for i, a in enumerate(cols)}

    def it(v):
        w = copy(v)
        w.children = [it(t) for t in v.children]
        w.tab = np.ascontiguousarray(v.tab[..., cols])
        w.ph = np.ascontiguousarray(v.ph[..., cols])
        w.words = [(imap[k], mask) for k, mask in v.words if k in imap]
        return w

    def cut(x):
        if len(x) < 3:
            return x

        def match(z):
            return [64 * imap[i // 64] + i % 64 for i in z]

        r = x[2]
        return [
            *x[:2],
            (
                dict(r, x=match(r["x"]), z=match(r["z"]))
                if isinstance(r, dict)
                else match(r)
            ),
        ]

    return cols, it(u), [cut(a) for a in cuts]


def joint(m, plans, n, rng):
    if hasattr(m,'native_tables'):
        from fast import build
        assert len(plans)==1
        compress_region=m.native_tables.start(plans[0])
    else:
        build,compress_region=base_build,compress
    js = sorted(plans[0]["active"])
    npol = len(plans)
    assert all(sorted(p["active"]) == js for p in plans)
    inside = {v for i in js for v in descendants(m.nodes[i])}
    outside = set(m.nodes) - inside
    assert all(v.children for v in outside)
    assert sum(len(m.nodes[i].S) for i in js) == len(m.Q)
    init = np.zeros((n, m.nw), np.uint64)
    for v in m.nodes + [m.tail]:
        if v not in inside:
            fill(rng, v, init, m.p)
    W = [init.copy() for _ in plans]
    pay = np.zeros((npol, n), np.int64)
    pre = [[0, 1.0] for _ in m.nodes]
    for i in js:
        u = m.nodes[i]
        cuts = [p["cuts"][i] for p in plans]
        if all(k[0] == 0 and k[1] == 1 for k in cuts):
            cols, v, _ = compress_region(m, u, [])
            Z, q = build(SimpleNamespace(nw=len(cols), p=m.p), v, n, rng, pre)
            pay += q
            for w in W:
                w[:, cols] ^= Z
            continue
        cols, v, cuts = compress_region(m, u, cuts)
        sm = SimpleNamespace(nw=len(cols), p=m.p)
        pre[i] = [99999, 1.0]
        pending = np.arange(n)
        needed = np.ones((npol, n), bool)
        dest = [np.zeros((n, len(cols)), np.uint64) for _ in plans]
        stock = offset = 0
        while len(pending):
            count = len(pending)
            if stock < count:
                size = max(100, int(count * 1.22) if count == n else int(count * 1.5))
                buff, q = build(sm, v, size, rng, pre)
                offset = 0
                stock = size
            F = buff[offset : offset + count]
            cost = q[offset : offset + count]
            offset += count
            stock -= count
            tie = rng.random(count)
            for j, c in enumerate(cuts):
                k, f = c[:2]
                h = score(v, F, c)
                want = needed[j, pending]
                ok = want & ((h < k) | ((h == k) & (tie < f)))
                pay[j, pending] += cost * want
                ids = pending[ok]
                dest[j][ids] = F[ok]
                needed[j, ids] = False
            pending = pending[needed[:, pending].any(axis=0)]
        for w, z in zip(W, dest):
            w[:, cols] ^= z
        pre[i] = [0, 1.0]
    return W, pay
