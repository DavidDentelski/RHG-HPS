"""Two gap adaptations to a complete spatial footprint with open time faces."""

from collections import defaultdict, deque
from functools import lru_cache
from itertools import combinations
from time import perf_counter

import numpy as np
import pymatching
from scipy.sparse.csgraph import shortest_path

from model import kind


def key(a, b):
    return (a, b) if a < b else (b, a)


class GapGraph:
    """One first-pass marginal matching graph per logical basis."""

    def __init__(self, m, j, region=None, crop=False, dense=False):
        self.xy = {
            i: q[:2]
            for i, q in enumerate(m.det)
            if kind(q) == 3 * j and q[2] >= getattr(m, "scoring_offset", 0) - 1
        }
        region = region or m.root
        visible = set(region.known)
        vv = [i for i in self.xy if i in visible]
        hh = [i for i in self.xy if i not in visible]
        self.vv, self.hh = vv, hh
        self.new = [i for i in (vv if dense else region.ids) if i in vv]
        self.hidden = set(hh)
        self.shadow = defaultdict(list)
        for i in hh:
            self.shadow[self.xy[i]].append(i)
        assert len(hh) >= 2 * m.d * (m.d - 1)
        self.ends = (m.m, m.m + 1)
        self.w = {}
        for a, b, attr in m.dec[j].edges():
            if a not in self.xy:
                continue
            if b is None:
                # Actual near and far spatial code boundaries.
                b = self.ends[0 if attr["fault_ids"] else 1]
                assert m.det[a][j] == [[2, 2 * m.d - 2], [1, 2 * m.d - 3]][j][int(b == self.ends[1])]
            else:
                assert b in self.xy and not attr["fault_ids"]
            assert attr["weight"] > 0 and key(a, b) not in self.w
            self.w[key(a, b)] = attr["weight"]
        if crop:
            # Two planar directions with virtual cuts through the local footprint.
            lo, hi = min(m.det[v][j] for v in vv), max(m.det[v][j] for v in vv)
            for (a, b), w in list(self.w.items()):
                if a in self.hidden:
                    a, b = b, a
                if (
                    a in vv
                    and b in self.hidden
                    and m.det[a][2] == m.det[b][2]
                    and not lo <= m.det[b][j] <= hi
                ):
                    del self.w[key(a, b)]
                    e = key(a, self.ends[int(m.det[b][j] > hi)])
                    self.w[e] = min(w, self.w.get(e, np.inf))
        self.restricted = pymatching.Matching()
        self.whole = pymatching.Matching()
        for (a, b), w in self.w.items():
            self.whole.add_edge(a, b, weight=w)
            if not self.hidden.intersection((a, b)):
                self.restricted.add_edge(a, b, weight=w)
        # Metric closure on the visible syndrome graph. Endpoints on space or
        # time boundaries absorb defects independently and never act as transit.
        nv = len(vv)
        index = {i: k for k, i in enumerate(vv)}
        mat = np.zeros((nv, nv))
        ext = []
        for (a, b), w in self.w.items():
            if a in index and b in index:
                mat[index[a], index[b]] = mat[index[b], index[a]] = w
            elif (a in index) != (b in index):
                v, h = (a, b) if a in index else (b, a)
                ext.append((index[v], h, w))
        D = shortest_path(mat, directed=False)
        self.edge = {(a, b): D[index[a], index[b]] for a, b in combinations(self.new, 2)}
        self.to_boundary = {a: min((D[index[a], v] + w, h) for v, h, w in ext) for a in self.new}
        self.checkopen = pymatching.Matching()
        for (a, b), w in self.w.items():
            self.checkopen.add_edge(a, b, weight=w)
        self.checkopen.set_boundary_nodes(set(hh) | set(self.ends))
        self.closed = lru_cache(None)(self._closed)
        self.open = lru_cache(None)(self._open)

    def _open(self, events):
        # Return cost and the (visible, endpoint, distance) tuples for
        # unpaired visible detectors in the minimum-weight open matching.
        if not events:
            return (0.0, ())
        a, *rest = events
        other = tuple(rest)
        cost, ans = self.open(other)
        d, b = self.to_boundary[a]
        options = [(cost + d, ans + ((a, b, d),))]
        for i, b in enumerate(other):
            cost, ans = self.open(other[:i] + other[i + 1 :])
            options.append((cost + self.edge[a, b], ans))
        return min(options)

    def _closed(self, events, restricted=False):
        graph = self.restricted if restricted else self.whole
        r = np.zeros(graph.num_detectors, dtype=np.uint8)
        if events:
            r[list(events)] = 1
        sols = []
        for bit in [0, 1]:
            r[self.ends[0]] = bit
            r[self.ends[1]] = bit ^ (len(events) % 2)
            path = frozenset(key(int(a), int(b)) for a, b in graph.decode_to_edges_array(r))
            sols.append((sum(self.w[e] for e in sorted(path)), path))
        return sols

    def frozen(self, events, phi=1.0):
        _, pairs = self.open(events)
        drop = {a: w for a, b, w in pairs if b in self.hidden}
        retained = tuple(i for i in events if i not in drop)
        (x, _), (y, _) = self.closed(retained, True)
        return max(0.0, abs(x - y) - phi * sum(drop.values()))

    def critical_shadow(self, s0, s1):
        # Symmetric difference joins the two spatial terminals. Discard cycles.
        adj = defaultdict(list)
        for x, y in sorted(s0 ^ s1):
            adj[x].append(y)
            adj[y].append(x)
        a, b = self.ends
        prev = {a: None}
        q = deque([a])
        while b not in prev:
            x = q.popleft()
            for y in adj[x]:
                if y not in prev:
                    prev[y] = x
                    q.append(y)
        nodes = set()
        u = prev[b]
        while u != a:
            nodes.update(self.shadow[self.xy[u]])
            u = prev[u]
        return sorted(nodes)

    def partial(self, events, depth=3):
        w, pairs = self.open(events)
        # Most likely boundary completion using the minimum chain. Each
        # time-boundary endpoint is toggled modulo two.
        chosen = set(events)
        for _, b, _ in pairs:
            if b in self.hidden:
                chosen.symmetric_difference_update([b])
        initial = tuple(sorted(chosen))
        assert abs(min(x for x, _ in self.closed(initial)) - w) < 1e-4
        best = float("inf")
        visited = {}

        def visit(s, rem, parent):
            nonlocal best
            (w0, s0), (w1, s1) = self.closed(s)
            t = max(w0, w1)
            if t > parent + 1.0e-9:
                return
            best = min(best, t)
            if not rem or visited.get(s, -1) >= rem:
                return
            visited[s] = rem
            for h in self.critical_shadow(s0, s1):
                visit(tuple(sorted(set(s) ^ {h})), rem - 1, t)

        visit(initial, depth, float("inf"))
        assert best >= w - 1e-5
        return max(0.0, best - w)

    def values(self):
        records = [
            tuple(v for i, v in enumerate(self.new) if (s >> i) & 1) for s in range(1 << len(self.new))
        ]
        for rec in records:
            r = np.zeros(self.checkopen.num_detectors, dtype=np.uint8)
            if rec:
                r[list(rec)] = 1
            _, cost = self.checkopen.decode(r, return_weight=True)
            assert abs(self.open(rec)[0] - cost) < 1.0e-4, (rec, cost, self.open(rec))
        t0 = perf_counter()
        f = np.array([self.frozen(r) for r in records])
        t1 = perf_counter()
        p = np.array([self.partial(r) for r in records])
        t2 = perf_counter()
        return (
            f,
            p,
            {
                "records": len(records),
                "frozen_s": t1 - t0,
                "partial_s": t2 - t1,
                "closed_solves": self.closed.cache_info().misses,
            },
        )


def scores(m):
    mask = np.arange(1 << len(m.root.ids))
    count = np.bitwise_count(mask)
    fr = np.zeros(len(mask))
    pa = np.zeros(len(mask))
    info = []
    arrays = {}
    for j in [0, 1]:
        g = GapGraph(m, j)
        f, p, details = g.values()
        ix = sum(((mask >> m.root.ids.index(v)) & 1) << i for i, v in enumerate(g.new))
        fr += np.exp(-f[ix])
        pa += np.exp(-p[ix])
        arrays["frozen_" + str(j)] = f
        arrays["partial_" + str(j)] = p
        info.append(details)
    return {"count": count, "frozen": fr, "partial": pa}, info, arrays
