"""RHG memory with arbitrary numbers of noisy planes and ideal exterior caps."""

from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np
import pymatching
import stim


def kind(x):
    return sum(i % 2 for i in x)


@lru_cache(None)
def nbr(x):
    return frozenset(
        v
        for i in range(3)
        for k in (-1, 1)
        if kind(v := tuple(a + k * (i == j) for j, a in enumerate(x))) in (1, 2)
    )


def layer(x, y):
    if kind(x) == 1:
        x, y = y, x
    a = next(i for i in range(3) if x[i] % 2 == 0)
    b = next(i for i in range(3) if y[i] % 2 == 1)
    return 2 * int((a - b) % 3 == 1) + int(y[3 - a - b] > x[3 - a - b])


def grid(d, t):
    cells = set(product(range(1, 2 * d), range(2 * d - 1), t))
    Q = {x for x in cells if kind(x) in (1, 2)}
    return Q, cells - Q


class Node:
    """A tile or merged region. S contains sites and done contains measured sites.
    The ids are fresh detectors. The known list also includes retained child checks.
    """

    def __init__(self, S, children, stage):
        self.S = S
        self.children = children
        self.stage = stage
        self.gates = [[] for _ in range(4)]


class Model:
    """Build the four-CZ-layer RHG schedule and one correlated decoder per basis.

    mono=True represents the continuous standard circuit. Otherwise, each group
    of four to seven time planes has a spatial assembly tree. Only measurement-complete
    checks within each subtree are eligible for a local veto.
    """

    def __init__(self, d, T, mono=False, p=0.005, validate=False, where=0, axis="y"):
        assert d in (5, 7, 9, 11)
        assert T >= 4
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
            # Assemble a clipped time boundary locally, before spatial merges.
            roots = []
            sizes = [4] * (T // 4)
            sizes[where] += T % 4
            offset = 0
            self.sizes = sizes
            for part, length in enumerate(sizes):
                prior = None
                for level in range(7):
                    groups = defaultdict(set)
                    for x, y, t in Q:
                        if not offset <= t < offset + length:
                            continue
                        i, j = (x - 1) // 4, y // 4
                        if axis == "x":
                            i, j = j, i
                        k = int(length > 4 and level == 0 and t >= offset + 4)
                        if level >= 2:
                            i = min(i, (d - 3) // 2)
                            j = min(j, (d - 3) // 2)
                        if level >= 3:
                            j //= 2
                        if level >= 4:
                            i //= 2
                        if level >= 5:
                            i = 0
                        if level >= 6:
                            j = 0
                        groups[i, j, k].add((x, y, t))
                    row = []
                    for key, S in sorted(groups.items()):
                        ch = [v for v in (prior or []) if v.S <= S]
                        if len(ch) == 1:
                            assert ch[0].S == S
                            row += ch
                            continue
                        if ch:
                            assert set.union(*(v.S for v in ch)) == S
                        u = Node(S, ch, level + 7 * part)
                        row.append(u)
                        self.nodes.append(u)
                    self.levels[part, level] = tuple(row)
                    prior = row
                assert len(prior) == 1
                roots.extend(prior)
                offset += length
            assert offset == T
            if len(roots) > 1:
                self.nodes.append(Node(Q, roots, 7 * len(roots)))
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
            assert set(roots[-1].S) <= Q
            for k, u in enumerate(roots):
                assert len(u.known) == (sizes[k] - 2) * d * (d - 1)
                assert {checks[i][2] for i in u.known} == set(
                    range(sum(sizes[:k]) + 1, sum(sizes[: k + 1]) - 1)
                )
            if len(roots) > 1:
                assert sum(map(len, self.root.gates)) == (len(roots) - 1) * len(self.ports) // 2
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

    def set_rate(self, p):
        """Change the physical probability and regenerate both correlated matching graphs."""
        self.p = p
        self.circs = [self.circuit(j) for j in (0, 1)]
        self.dec = [
            pymatching.Matching.from_detector_error_model(
                c.detector_error_model(decompose_errors=True), enable_correlations=True
            )
            for c in self.circs
        ]

    def circuit(self, j):
        # Same physical noisy slab for both tests. Terminate on even planes
        # for X and odd planes for Z. The exterior plane counts fix parity.
        d = self.d
        P = self.p
        A, C = grid(d, range(-2 + j, self.T + 1 + (j ^ (self.T % 2))))
        assert self.big <= A
        idx = {x: i for i, x in enumerate(sorted(A, key=lambda v: v[::-1]))}
        c = stim.Circuit()
        for x, i in idx.items():
            c.append("QUBIT_COORDS", [i], x)
        c.append("RX", range(len(A)))
        c.append("Z_ERROR", sorted(idx[q] for q in self.Q), P)
        M = []
        for k, g in enumerate(self.gates):
            if g:
                a = [idx[x] for e in sorted(g) for x in e]
                assert len(set(a)) == len(a)
                c.append("CZ", a)
                c.append("DEPOLARIZE2", a, P)
                c.append("TICK")
            if k % 4 == 3:
                qs = sorted(q for u in self.nodes if u.stage == k // 4 for q in u.meas)
                if qs:
                    c.append("MX", [idx[x] for x in qs], P)
                    M += qs
        assert set(M) == self.Q - self.ports
        for k in range(4):
            edges = [
                (x, y)
                for x in sorted(A)
                for y in sorted(nbr(x) & A)
                if kind(x) == 2 and layer(x, y) == k and not {x, y} <= self.Q
            ]
            assert not {v for e in edges for v in e} & set(M)
            if edges:
                c.append("CZ", [idx[x] for e in edges for x in e])
                c.append("TICK")
        c.append("MX", [idx[x] for x in sorted(self.ports)], P)
        M += sorted(self.ports)
        c.append("MX", [idx[x] for x in sorted(A - self.Q)])
        M += sorted(A - self.Q)
        assert len(set(M)) == len(M) == len(A)
        rec = {x: stim.target_rec(i - len(M)) for i, x in enumerate(M)}
        for v in self.det + sorted(C - set(self.det)):
            c.append("DETECTOR", [rec[x] for x in sorted(nbr(v) & A)], v)
        L = {q for q in A if (q[0] == 1 and kind(q) == 1 if j == 0 else q[1] == 0 and kind(q) == 2)}
        assert len(L) == d * (self.T // 2 + 2 + (self.T % 2) * (1 - j)) and L & self.big == self.L[j]
        c.append("OBSERVABLE_INCLUDE", [rec[x] for x in sorted(L)], 0)
        if self.validate:
            assert c.without_noise().count_determined_measurements() == len(C) + 1
        return c

    def faults(self):
        # Reverse-propagate Pauli faults through each site’s remaining CZs.
        # Each word vector holds detector flips followed by the X and Z logical flips.
        # The 16 entries at a CZ are indexed by its four Pauli bits (XI, ZI, IX, IZ).
        def pack(z):
            return np.array([(z >> (64 * k)) & ((1 << 64) - 1) for k in range(self.nw)], np.uint64)

        Z = {q: 0 for q in self.big}
        for i, U in enumerate([nbr(x) & self.big for x in self.det] + self.L):
            for q in U:
                Z[q] |= 1 << i
        X = {q: 0 for q in self.Q}
        for q in self.ports:
            (other,) = nbr(q) & (self.big - self.Q)
            X[q] = Z[other]
        self.tail = Node(set(), [], self.root.stage + 1)
        self.tail.gates = [[]] * 4
        self.tail.meas = sorted(self.ports)
        for u in reversed(self.nodes + [self.tail]):
            columns = []
            for g in reversed(u.gates):
                for x, y in g:
                    columns.append([X[x], Z[x], X[y], Z[y]])
                    X[x] ^= Z[y]
                    X[y] ^= Z[x]
            u.tab = np.zeros((len(columns), 16, self.nw), np.uint64)
            for i, F in enumerate(columns):
                for j, col in enumerate(F):
                    u.tab[i, 2**j : 2 ** (j + 1)] = u.tab[i, : 2**j] ^ pack(col)
            ph = [Z[q] for q in u.meas]
            if not u.children:
                ph.extend(Z[q] for q in sorted(u.S))
            u.ph = np.array([pack(col) for col in ph], np.uint64).reshape(-1, self.nw)
        assert sum(len(u.ph) for u in self.nodes + [self.tail]) == 2 * len(self.Q)
        if not self.mono and self.validate:
            for u in self.nodes:
                descendants = [u]
                for v in descendants:
                    descendants.extend(v.children)
                for v in self.nodes + [self.tail]:
                    if v not in descendants:
                        assert not np.any(v.tab & pack(u.mask)) and not np.any(v.ph & pack(u.mask))

    def decode(self, W):
        """Decode both terminations on the same bulk draws in bounded-memory chunks."""
        if len(W) > 4096:
            return np.vstack([self.decode(W[i : i + 4096]) for i in range(0, len(W), 4096)])
        x = np.unpackbits(W.view(np.uint8), axis=1, bitorder="little")
        S = np.zeros((len(x), max(c.num_detectors for c in self.circs)), np.uint8)
        S[:, : self.m] = x[:, : self.m]
        return np.column_stack(
            [
                m.decode_batch(
                    np.ascontiguousarray(S[:, : self.circs[j].num_detectors]),
                    enable_correlations=True,
                )[:, 0]
                != x[:, self.m + j]
                for j, m in enumerate(self.dec)
            ]
        )
