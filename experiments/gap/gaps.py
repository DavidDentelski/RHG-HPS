"""Archived sector and whole-segment scoring functions, no pilot runs or seed imports."""
import numpy as np, copy, pymatching, stim
from collections import defaultdict
from functools import lru_cache
from scoring import GapGraph, key
from model import Model


names = ["count", "mac_count", "frozen", "partial"]


# Source graph for a four-plane segment that starts at odd t. Keep its physical time parity.
def phase(m):
    t0 = m.sizes[0]
    b = copy.copy(m)
    b.dec = []
    b.scoring_offset = t0
    for c in m.circs:
        ids = {i for i, xyz in c.get_final_qubit_coordinates().items() if t0 <= xyz[2] < m.T}
        o = stim.Circuit()
        for a in c:
            if a.name in ["MX", "Z_ERROR", "DEPOLARIZE2"]:
                step = 2 if a.name == "DEPOLARIZE2" else 1
                tg = a.targets_copy()
                for i in range(0, len(tg), step):
                    sub = tg[i : i + step]
                    if all(z.value in ids for z in sub):
                        o.append(a.name, sub, a.gate_args_copy())
                    elif a.name == "MX":
                        o.append(a.name, sub)
            else:
                o.append(a)
        b.dec.append(
            pymatching.Matching.from_detector_error_model(
                o.detector_error_model(decompose_errors=True), enable_correlations=True
            )
        )
    return b




class Fast(GapGraph):
    def __init__(self, m, j):
        super().__init__(m, j, dense=True)
        self.nn = 0
        self.cached = lru_cache(70000)(self._one)

    def op(self, events):
        if not events:
            return 0.0, ()
        if len(events) <= 10:
            if self.open.cache_info().currsize >= 120000:
                self.open.cache_clear()
            return self.open(events)
        # Sparse matching gives exact open cost. Trace each path to a visible defect.
        r = np.zeros(self.checkopen.num_detectors, np.uint8)
        r[list(events)] = 1
        mates = self.checkopen.decode_to_matched_dets_dict(r)
        source = [i for i in events if mates[i] is None]
        w = sum(self.edge[key(i, j)] for i, j in mates.items() if j is not None and i < j)
        return w + sum(self.to_boundary[i][0] for i in source), tuple(
            (i, self.to_boundary[i][1], self.to_boundary[i][0]) for i in source
        )

    def _one(self, events):
        w, pairs = self.op(events)
        drop = {a: dist for a, b, dist in pairs if b in self.hidden}
        retained = tuple(i for i in events if i not in drop)
        chosen = set(events)
        for _, b, _ in pairs:
            if b in self.hidden:
                chosen.symmetric_difference_update([b])
        initial = tuple(sorted(chosen))
        (x, _), (y, _) = self._closed(retained, True)
        f = max(0.0, abs(x - y) - sum(drop.values()))
        d1 = d3 = np.inf
        frontier = {initial: np.inf}
        seen = set()
        for depth in range(4):
            if not frontier:
                break
            opts = list(frontier)
            self.nn += len(opts)
            z = np.zeros((len(opts) * 2, self.whole.num_detectors), np.uint8)
            for i, ev in enumerate(opts):
                if ev:
                    z[2 * i : 2 * i + 2, list(ev)] = 1
                z[2 * i + 1, self.ends[0]] = 1
                z[2 * i + 1 - len(ev) % 2, self.ends[1]] = 1
            ws = self.whole.decode_batch(z, return_weights=True)[1].reshape(-1, 2)
            if depth == 0:
                assert abs(ws.min() - w) < 1e-4, (ws, w)
            ws = ws.max(1)
            new = {}
            for i, k in enumerate(opts):
                if ws[i] > frontier[k] + 1e-6:
                    continue
                seen.add(k)
                d3 = min(d3, ws[i])
                if depth <= 1:
                    d1 = min(d1, ws[i])
                if depth == 3:
                    continue
                a, b = [
                    frozenset(key(int(x), int(y)) for x, y in self.whole.decode_to_edges_array(y))
                    for y in z[2 * i : 2 * i + 2]
                ]
                for h in self.critical_shadow(a, b):
                    v = tuple(sorted(set(k) ^ {h}))
                    if v not in seen:
                        new[v] = max(new.get(v, -np.inf), ws[i])
            frontier = new
        assert d3 >= w - 1e-4
        return len(events), f, max(0.0, d3 - w), max(0.0, d1 - w)




class Face(Fast):
    def __init__(self, m, j, u):
        GapGraph.__init__(self, m, j, region=u, dense=True)
        self.nn = 0
        self.cached = lru_cache(8000)(self._one)




def score(ss, gs):
    x = np.unpackbits(ss, axis=1, bitorder="little")
    vals = []
    for z in gs:
        vals.append(
            np.array([z.cached(tuple(i for i in z.vv if row[i])) for row in x], float).reshape(-1, 4)
        )
    a, b = vals

    def arr(v):
        return np.logaddexp(-a[:, v], -b[:, v])

    return np.column_stack(
        [a[:, 0] + b[:, 0], np.logaddexp(a[:, 0], b[:, 0]), arr(1), arr(2), arr(3)]
    ).round(5)


def choose(mass, score, A):
    if A >= 1 - 1e-13:
        return np.ones(len(mass))
    if A <= mass[0] + 1e-13:
        assert abs(A - mass[0]) < 1e-10
        return (np.arange(len(mass)) == 0).astype(float)
    s = np.array(score, float).round(9)
    s[0] = -np.inf
    order = np.argsort(s)
    threshold = s[order[np.searchsorted(mass[order].cumsum(), A)]]
    a = (s < threshold).astype(float)
    tied = s == threshold
    a[tied] = np.clip((A - a @ mass) / mass[tied].sum(), 0, 1)
    assert abs(a @ mass - A) < 1e-11 and a[0] == 1
    return a
