"""Even-depth construction adapted from RHG_Depth_Checks/model.py.
Inherit the project's unchanged noise, cap, fault, and decoder implementations.
"""
from collections import defaultdict
import numpy as np

from .model import Model as BaseModel, Node, grid, kind, layer, nbr


class Model(BaseModel):
    """Build the four-CZ-layer RHG schedule and one correlated decoder per basis.

    mono=True represents the continuous standard circuit. Otherwise, each group
    of four time planes has a spatial assembly tree. Only measurement-complete
    checks within each subtree are eligible for a local veto.
    """

    def __init__(self, d, T, mono=False, p=0.005, validate=False):
        assert d in (5, 7, 9, 11)
        assert T >= 6 and T % 2 == 0
        self.T = T
        self.validate = validate
        self.d = d
        self.mono = mono
        self.name = ("std" if mono else "ps") + str(d)
        self.levels = {}
        self.Q, C = grid(d, range(T))
        Q = self.Q
        assert len(Q) == T * (3 * d * (d - 1) + 1)
        self.ports = {q for q in Q if any(v[2] not in range(T) for v in nbr(q))}
        assert len(self.ports) == 2 * (d * d + (d - 1) ** 2)
        self.nodes = []
        if mono:
            self.nodes = [Node(Q, [], 0)]
        else:
            # Spatial stages: 4x4x4 tiles, boundary completion, y pairs,
            # x pairs, all x, all y. Singleton groups incur no new operation.
            roots = []
            for offset in range(0, T, 4):
                if T - offset == 2:
                    # Plain two-plane termination. Same internal CZ order as the
                    # standard circuit, with a noisy irreversible attachment.
                    S = {q for q in Q if q[2] >= offset}
                    self.remainder = Node(S, [], 6 * (offset // 4))
                    self.nodes.append(self.remainder)
                    roots.append(self.remainder)
                    break
                prior = None
                for level in range(6):
                    groups = defaultdict(set)
                    for x, y, t in Q:
                        if not offset <= t < offset + 4:
                            continue
                        i = (x - 1) // 4
                        j = y // 4
                        if level >= 1:
                            i = min(i, (d - 3) // 2)
                            j = min(j, (d - 3) // 2)
                        if level >= 2:
                            j //= 2
                        if level >= 3:
                            i //= 2
                        if level >= 5:
                            j = 0
                        if level >= 4:
                            i = 0
                        groups[i, j].add((x, y, t))
                    row = []
                    for key, S in sorted(groups.items()):
                        ch = [v for v in (prior or []) if v.S <= S]
                        if len(ch) == 1:
                            assert ch[0].S == S
                            row += ch
                            continue
                        if ch:
                            assert set.union(*(v.S for v in ch)) == S
                        u = Node(S, ch, level + 6 * (offset // 4))
                        row.append(u)
                        self.nodes.append(u)
                    self.levels[(offset // 4, level)] = tuple(row)
                    prior = row
                assert len(prior) == 1
                roots.extend(prior)
            # These seams are disjoint on every wire and each follows both
            # adjacent segments locally. Schedule replay interleaves them.
            self.nodes.append(Node(Q, roots, 6 * len(roots)))
        self.root = self.nodes[-1]
        free = Q - self.ports
        checks = []
        for i, u in enumerate(self.nodes):
            u.i = i
            owner = {q: j for j, v in enumerate(u.children) for q in v.S}
            for x in sorted(u.S):
                if kind(x) != 2:
                    continue
                for y in sorted(nbr(x) & u.S):
                    if not u.children or owner[x] != owner[y]:
                        u.gates[layer(x, y)].append((x, y))
            u.meas = sorted(q for q in u.S & free if (nbr(q) & Q) <= u.S)
            free.difference_update(u.meas)
            M = set(u.meas).union(*(v.done for v in u.children))
            u.done = M
            flags = sorted(c for c in C - set(checks) if (nbr(c) & Q) <= M)
            u.ids = list(range(len(checks), len(checks) + len(flags)))
            checks += flags
            u.known = sorted([k for v in u.children for k in v.known] + u.ids)
            u.mask = sum(1 << i for i in u.known)
            u.fresh = sum(1 << i for i in u.ids)
        assert not free and set(checks) == {c for c in C if 1 <= c[2] <= T - 2}
        if not mono:
            size = d * d + (d - 1) ** 2
            nc = 2 * d * (d - 1)
            n_seams = len(self.root.children) - 1
            assert (
                len(self.root.meas) == 2 * size * n_seams
                and sum(map(len, self.root.gates)) == size * n_seams
            )
            for i in range(1, n_seams + 1):
                assert (
                    sum(max(x[2], y[2]) == 4 * i for g in self.root.gates for x, y in g)
                    == size
                )
            for k, u in enumerate(self.root.children):
                if T % 4 and u is self.remainder:
                    assert not u.known and len(u.S) == 2 * (3 * d * (d - 1) + 1)
                    continue
                assert u.known == list(range(k * nc, k * nc + nc))
                assert {checks[i][2] for i in u.known} == {1 + k * 4, 2 + k * 4}
        self.k = len(checks)
        self.big, Ce = grid(d, range(-1, T + 1))
        self.det = checks + sorted(Ce - set(checks))
        self.m = len(self.det)
        self.nw = (self.m + 2 + 63) // 64
        for u in self.nodes:
            u.words = [
                (i, np.uint64((u.mask >> (64 * i)) & ((1 << 64) - 1)))
                for i in range(self.nw)
                if (u.mask >> (64 * i)) & ((1 << 64) - 1)
            ]
        self.L = [
            {q for q in self.big if q[0] == 1 and kind(q) == 1},
            {q for q in self.big if q[1] == 0 and kind(q) == 2},
        ]
        self.gates = [[] for _ in range(4 * (1 + max(u.stage for u in self.nodes)))]
        for u in self.nodes:
            for k, g in enumerate(u.gates):
                self.gates[4 * u.stage + k] += g
        edges = [frozenset(e) for g in self.gates for e in g]
        assert len(set(edges)) == len(edges) == sum(len(nbr(x) & Q) for x in Q) // 2
        self.faults()
        self.set_rate(p)
