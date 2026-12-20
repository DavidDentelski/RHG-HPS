"""Replay a feasible serial preparation schedule, checking each wire against Stim."""

from collections import defaultdict
from functools import lru_cache
from itertools import permutations


def circuits(m):
    sites = m.Q
    from model import phys

    back = {phys(q, m.d, m.gate): q for q in m.Q}
    ports = m.ports if m.T == 4 else {q for q in m.ports if q[2] == m.T - 1}
    ref = None
    for circuit in m.circs:
        idx = {
            i: back.get(tuple(map(int, x)))
            for i, x in circuit.get_final_qubit_coordinates().items()
        }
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
        assert (
            self.done == self.ref
            and self.live == self.ports
            and self.started == set(self.ref)
        )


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
