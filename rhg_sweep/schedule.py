"""Replay a feasible serial preparation schedule, checking each wire against Stim."""

import json
from collections import defaultdict
from functools import lru_cache
from itertools import permutations

import numpy as np

from .model import nbr
from .sample import DATA


def circuits(m):
    sites = m.Q
    ports = m.ports if m.T == 4 else {q for q in m.ports if q[2] == 7}
    ref = None
    for circuit in m.circs:
        idx = {i: tuple(map(int, x)) for i, x in circuit.get_final_qubit_coordinates().items()}
        maps = defaultdict(list)
        for inst in circuit:
            if inst.name != "CZ":
                continue
            t = [idx[v.value] for v in inst.targets_copy()]
            for a, b in zip(t[::2], t[1::2]):
                if a in sites and b in sites:
                    maps[a].append(b)
                    maps[b].append(a)
        if ref is not None:
            assert ref == maps
        ref = maps
    assert set(ref) == sites
    return ref, ports


class Replay:
    def __init__(self, m):
        self.d = m.d
        self.standard = m.mono
        self.ref, self.ports = circuits(m)
        self.done = defaultdict(list)
        self.live = set()
        self.started = set()
        self.rows = []
        self.peak = 0

    def act(self, stage, allocate, edges, release):
        n = len(self.live)
        assert not self.started & allocate
        self.live.update(allocate)
        self.started.update(allocate)
        peak = len(self.live)
        self.peak = max(self.peak, peak)
        tmin = min(q[2] for q in self.live)
        tmax = max(q[2] for q in self.live)
        if self.standard:
            assert tmax - tmin < 4
        for a, b in edges:
            assert {a, b} <= self.live
            for x, y in [(a, b), (b, a)]:
                assert self.ref[x][len(self.done[x])] == y
                self.done[x].append(y)
        assert release <= self.live
        assert not self.ports & release
        for q in release:
            assert self.ref[q] == self.done[q]
        self.live -= release
        self.rows.append(
            {
                "distance": self.d,
                "step": len(self.rows) + 1,
                "operation": stage,
                "live_before": n,
                "prepared": len(allocate),
                "first_plane": tmin,
                "last_plane": tmax,
                "live_during": peak,
                "CZ_count": len(edges),
                "measured_and_released": len(release),
                "live_after": len(self.live),
                "peak_so_far": self.peak,
            }
        )

    def check(self):
        assert self.done == self.ref and self.live == self.ports and self.started == set(self.ref)


@lru_cache(None)
def best(u):
    def value(order):
        held = peak = 0
        for c in order:
            peak = max(peak, held + best(c)[0])
            held += len(c.S - c.done)
        return peak if order else len(u.S)

    order = min(permutations(u.children), key=value)
    return value(order), order


def counts(m, part, L):
    # Propagate sets of required sections forward in the per-wire CZ order.
    # A consumed wire is releasable exactly when all prerequisites are met.
    roots = m.levels[part, L]
    n = len(roots)
    active = {q: 0 for q in m.Q if q[2] < 4 * part}
    for i, u in enumerate(roots):
        for q in u.S:
            active[q] = 1 << i
    req = {q: active.get(q, 1 << n) for q in m.Q}
    for layer in m.gates:
        for x, y in layer:
            req[x] = req[y] = req[x] | req[y]
    diff = np.zeros(1 << n, np.int64)
    for q, bit in active.items():
        diff[bit] += 1
        if req[q] < (1 << n) and not (q in m.ports and q[2] == 7):
            diff[req[q]] -= 1
    for j in range(n):
        b = 1 << j
        v = diff.reshape(-1, 2 * b)
        v[:, b:] += v[:, :b]
    return diff.tolist()


def choose(m, L):
    h0, h1 = counts(m, 0, L), counts(m, 1, L)
    cost = [best(u)[0] for u in m.levels[0, L]]
    assert cost == [best(u)[0] for u in m.levels[1, L]]
    opt = [None] * len(h0)
    opt[0] = (0, 0, ())
    for mask in range(len(h0) - 1):
        peak, total, old = opt[mask]
        for k, z in enumerate(cost):
            if mask >> k & 1:
                continue
            t = mask | (1 << k)
            val = (
                max(peak, h0[mask] + z, h1[mask] + z),
                total + h0[mask] + h1[mask] + 2 * z,
                old + (k,),
            )
            if opt[t] is None or val < opt[t]:
                opt[t] = val
    return opt[-1], (h0, h1)


def resource(m):
    r = Replay(m)
    L = 2

    def visit(u):
        old = set(r.live)
        for c in best(u)[1]:
            visit(c)
        r.act(
            ("Local join " if u.children else "Tile ") + str(u.i),
            set() if u.children else u.S,
            [edge for group in u.gates for edge in group],
            set(u.meas),
        )
        assert r.live == old | (u.S - u.done)
        for k in u.known:
            assert (nbr(m.det[k]) & m.Q) <= u.done
        assert old.isdisjoint(u.S)

    if m.T == 4:
        visit(m.root)
        assert r.peak == best(m.root)[0]
        return r
    (peak, _, order), h = choose(m, L)
    seam_count = 0
    for part in range(2):
        mask = 0
        for i in order:
            u = m.levels[part, L][i]
            n = len(r.live)
            assert n == h[part][mask]
            visit(u)
            # Only now is this isolated, accepted section attached.
            links = []
            while True:
                nxt = {
                    x: r.ref[x][len(r.done[x])] for x in r.live if len(r.done[x]) < len(r.ref[x])
                }
                available = sorted((x, y) for x, y in nxt.items() if x < y and nxt.get(y) == x)
                if not available:
                    break
                r.act("Attach accepted section " + str(u.i), set(), available, set())
                links += available
            finish = {x for x in r.live - r.ports if len(r.ref[x]) == len(r.done[x])}
            r.act("Release finished sites for " + str(u.i), set(), [], finish)
            mask |= 1 << i
            assert len(r.live) == h[part][mask]
            seam_count += sum(x[2] != y[2] for x, y in links)
        assert len(r.live) == len(r.ports)
    assert peak == r.peak and seam_count == len(r.ports)
    return r


def replay(m):
    if m.mono:
        r = Replay(m)
        order = json.loads((DATA / "schedules.json").read_text())[f"{m.T}-{m.d - 2}"]
        edges = [e for g in m.gates for e in sorted(g)]
        assert sorted(order) == list(range(len(edges)))
        for j in order:
            e = edges[j]
            r.act(
                f"CZ {j}",
                set(e) - r.started,
                [e],
                {q for q in e if q not in r.ports and len(r.done[q]) + 1 == len(r.ref[q])},
            )
    else:
        r = resource(m)
        best.cache_clear()
    r.check()
    return r
