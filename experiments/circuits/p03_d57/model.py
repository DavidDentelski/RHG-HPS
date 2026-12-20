"""Interface RHG Clifford pilots. All coordinates are local until the lab map phys()."""

from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np
import pymatching
import stim


def kind(x):
    return sum(i % 2 for i in x[:3])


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


def data(q):
    return (q[0] + q[1]) % 2 == 1


def patch(d, start, end, b):
    a, c = grid(d, range(start, end + 1))
    return tuple({q + (b,) for q in z} for z in [a, c])


def mirror(q, swap=False):
    x, y, t, b = q
    return y + 1, x - 1, t, b ^ int(swap)


def checks(A, C, folds, links):
    out = {}
    for q in sorted(C):
        S = nbr(q) & A
        if (q[3], q[2]) in links:
            a = mirror(q)[:3] + (links[q[3], q[2]],)
            assert a in A
            S = S | {a}
        if (q[3], q[2]) in folds:
            assert mirror(q) in A
            S = S | {mirror(q)}
        out[q] = frozenset(S)
    return out


def fold_edges(A, add):
    return [
        (q, mirror(q))
        for q in sorted(A)
        if data(q) and (q[3], q[2]) in add and q < mirror(q)
    ]


def spin(q, folds):
    if data(q) and q == mirror(q):
        return folds.get((q[3], q[2]), 0) * (-1) ** q[1]
    return 0


def phys(q, d, gate):
    return q


def visible(gate, q, pars):
    return pars[q[3]][2][q[3], q[2]]


def segment(t):
    return max(0, (t - 1) // 4)


def region_tree(d, T, Q, mono, blocks):
    if mono:
        return [Node(Q, [], 0)]
    nodes = []
    roots = []
    for seg, b in product(range((T - 1) // 4), range(blocks)):
        prev = []
        for level in range(7):
            groups = defaultdict(set)
            for x, y, t, c in Q:
                if c != b or segment(t) != seg:
                    continue
                i, j = (x - 1) // 4, y // 4
                k = int(level == 0 and t == 4)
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
                groups[i, j, k].add((x, y, t, b))
            row = []
            for key, S in sorted(groups.items()):
                ch = [v for v in prev if v.S <= S]
                if len(ch) == 1:
                    assert ch[0].S == S
                    row += ch
                    continue
                u = Node(S, ch, level)
                u.block = b
                u.seg = seg
                u.key = key
                row.append(u)
                nodes.append(u)
            prev = row
        assert len(prev) == 1
        roots += prev
    # Irreversible gate and join. No extra gates enter offline pieces.
    nodes.append(Node(Q, roots, 7))
    return nodes


class Model:
    def __init__(self, job, d, p, mono=False, validate=True):
        self.job = job
        self.d = d
        self.gate = job.name
        self.p = p
        self.mono = mono
        self.T = T = job.T
        blocks = self.blocks = job.n
        self.spec = job.spec
        self.folds = job.folds
        Q, C = (
            set.union(*z) for z in zip(*(patch(d, 0, T - 1, b) for b in range(blocks)))
        )
        self.Q = Q
        assert len(Q) == blocks * T * (3 * d * (d - 1) + 1)
        self.ports = {q for q in Q if data(q) and q[2] in (0, T - 1)}
        self.output = {q for q in self.ports if q[2] == T - 1}
        self.nodes = region_tree(d, T, Q, mono, blocks)
        self.root = self.nodes[-1]
        base = checks(Q, {q for q in C if 0 < q[2] < T - 1}, self.folds, job.links)
        self.base = base
        extra = [
            (q, mirror(q)[:3] + (job.links[q[3], q[2]],))
            for q in sorted(Q)
            if data(q) and (q[3], q[2]) in job.links and q[3] < job.links[q[3], q[2]]
        ]
        assert len(extra) == sum(map(len, job.cross.values())) * (d * d + (d - 1) ** 2)
        extra += fold_edges(Q, self.folds)
        self.extra = extra
        adj = {q: set(nbr(q) & Q) for q in Q}
        for a, b in extra:
            adj[a].add(b)
            adj[b].add(a)
        free = Q - self.ports
        det = []
        seen_det = set()
        bysite = defaultdict(list)
        for q, S in base.items():
            for x in S:
                bysite[x].append(q)
        for i, u in enumerate(self.nodes):
            u.i = i
            owner = {q: j for j, v in enumerate(u.children) for q in v.S}
            for x in sorted(u.S):
                if kind(x) != 2:
                    continue
                for y in sorted(nbr(x) & u.S):
                    if not u.children or owner[x] != owner[y]:
                        u.gates[layer(x, y)].append((x, y))
            if u is self.root:
                if not mono:

                    def seam(e):
                        return segment(e[0][2]) != segment(e[1][2])

                    joins = [e for g in u.gates for e in g if seam(e)]
                    u.gates = [[e for e in g if not seam(e)] for g in u.gates]
                    assert len(joins) == len(self.output) * (job.segs - 1)
                    # Gate each outgoing/incoming port before its temporal CZ.
                    u.gates += [extra, joins]
                else:
                    u.gates.append(extra)
            u.meas = sorted(q for q in free & u.S if adj[q] <= u.S)
            free.difference_update(u.meas)
            u.done = set(u.meas).union(*(v.done for v in u.children))
            possible = {c for q in u.done for c in bysite[q]} - seen_det
            flags = sorted(c for c in possible if base[c] <= u.done)
            u.ids = list(range(len(det), len(det) + len(flags)))
            det += flags
            seen_det.update(flags)
            u.known = sorted([k for v in u.children for k in v.known] + u.ids)
            u.mask = sum(1 << j for j in u.known)
        assert not free and set(det) == set(base)
        self.det = det
        self.gates = [g for u in self.nodes for g in u.gates if g]
        assert sum(map(len, self.gates)) == sum(map(len, adj.values())) // 2
        self.tail = Node(set(), [], 8)
        self.tail.meas = sorted(self.ports)
        self.sigs = [base[q] for q in det]
        self.ids = []
        self.circs = []
        self.dec = []
        self.full = []
        self.flows = []
        self.meta = []
        for j, test in enumerate(self.spec):
            A, M, S, C = self.make_test(j, validate)
        from outputs import bind

        if hasattr(job, "single_maps"):
            bind(self, A, M, S, C)
        self.nw = (len(self.sigs) + 63) // 64
        if not self.mono:
            self.faults(validate)

    def make_test(self, j, validate):
        gate = self.gate
        name, pars, add = self.spec[j]
        A, C = (
            set.union(*z)
            for z in zip(*(patch(self.d, v[0], v[1], b) for b, v in enumerate(pars)))
        )
        assert self.Q <= A
        folds = self.folds | add
        S = checks(A, C, folds, self.job.links)
        L = frozenset(q for q in A if data(q) and self.logical(q, pars))
        idx = {
            q: i
            for i, q in enumerate(sorted(A, key=lambda q: (q[3], q[2], q[1], q[0])))
        }
        c = stim.Circuit()
        for q, i in idx.items():
            c.append("QUBIT_COORDS", [i], phys(q, self.d, gate))
        c.append("RX", range(len(A)))
        c.append("Z_ERROR", sorted(idx[q] for q in self.Q), self.p)
        M = []
        measured = set()

        def cz(g, noisy):
            ids = [idx[q] for e in g for q in e]
            if not ids:
                return
            assert len(ids) == len(set(ids)) and measured.isdisjoint(
                q for e in g for q in e
            )
            c.append("CZ", ids)
            if noisy:
                c.append("DEPOLARIZE2", ids, self.p)
            c.append("TICK")

        def meas(qs, noisy):
            if not qs:
                return
            for s in [1, -1]:
                a = [idx[q] for q in qs if spin(q, folds) == s]
                if a:
                    c.append("S" if s == 1 else "S_DAG", a)
            c.append("MX", [idx[q] for q in qs], self.p if noisy else 0)
            M.extend(qs)
            measured.update(qs)

        for u in self.nodes:
            for g in u.gates:
                cz(g, True)
            meas(u.meas, True)
        for k in range(4):
            cz(
                [
                    (x, y)
                    for x in sorted(A)
                    if kind(x) == 2
                    for y in sorted(nbr(x) & A)
                    if layer(x, y) == k and not {x, y} <= self.Q
                ],
                False,
            )
        cz(fold_edges(A, add), False)
        meas(sorted(self.ports), True)
        meas(sorted(A - self.Q), False)
        assert len(M) == len(set(M)) == len(A)
        rec = {q: stim.target_rec(i - len(M)) for i, q in enumerate(M)}
        full = c.copy()
        used = []
        # The order is deterministic and shared across arms. All inner checks are recorded for PS.
        for v in self.det + sorted(C - set(self.det)):
            args = [rec[x] for x in sorted(S[v])]
            full.append("DETECTOR", args, phys(v, self.d, gate))
            if visible(gate, v, pars):
                c.append("DETECTOR", args, phys(v, self.d, gate))
                used.append(S[v])
        for circ in (c, full):
            circ.append("OBSERVABLE_INCLUDE", [rec[q] for q in sorted(L)], 0)
        if validate:
            full.detector_error_model()

            # A graph state measured in X/Y has deterministic support ker(A+D_Y).
            # Separately check linear independence of the stated detectors + logical.
            def rank(rows):
                seen = {}
                for r in rows:
                    while r:
                        i = r.bit_length() - 1
                        if i not in seen:
                            seen[i] = r
                            break
                        r ^= seen[i]
                return len(seen)

            n = None
        if validate and len(A) < 11000:
            adj = {q: (1 << idx[q]) if spin(q, folds) else 0 for q in A}
            for q in A:
                adj[q] ^= sum(1 << idx[t] for t in nbr(q) & A)
            for q, t in self.extra + fold_edges(A, add):
                adj[q] ^= 1 << idx[t]
                adj[t] ^= 1 << idx[q]
            n = len(A) - rank(adj.values())
            assert n >= len(C) + 1, (name, n, len(C) + 1)
            assert (
                rank(sum(1 << idx[t] for t in z) for z in list(S.values()) + [L])
                == len(C) + 1
            )
            for z in list(S.values()) + [L]:
                col = 0
                for t in z:
                    col ^= adj[t]
                assert col == 0
        lookup = {s: i for i, s in enumerate(self.sigs)}
        ix = []
        for s in used + [L]:
            if s not in lookup:
                lookup[s] = len(self.sigs)
                self.sigs.append(s)
            ix.append(lookup[s])
        self.ids.append(ix)
        self.circs.append(c)
        self.full.append(full)
        dem = c.detector_error_model(decompose_errors=True)
        self.dec.append(
            pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        )
        self.meta.append(
            dict(
                name=name,
                checks=len(C),
                used=len(used),
                determined=n if validate else None,
            )
        )

        return A, M, S, C

    def logical(self, q, pars):
        x, y, t, b = q
        return pars[b][2][b, t] and (y == 0 if t % 2 else x == 1)

    def faults(self, validate):
        """Pack the linear Pauli response to all checks and terminations.

        Each CZ has bits XI, ZI, IX, IZ. S and its inverse add the same
        X-to-Z response. Input and output CZs with ideal caps propagate
        bulk errors to the adjacent ideal measurement.
        """

        def pack(z):
            return np.frombuffer(z.to_bytes(8 * self.nw, "little"), np.uint64)

        Z = defaultdict(int)
        for i, U in enumerate(self.sigs):
            for q in U:
                Z[q] |= 1 << i
        X = {q: Z[q] if spin(q, self.folds) else 0 for q in self.Q}
        for q in self.ports:
            other = (*q[:2], -1 if q[2] == 0 else self.T, q[3])
            X[q] ^= Z[other]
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
            u.words = (
                [
                    (i, np.uint64((u.mask >> (64 * i)) & ((1 << 64) - 1)))
                    for i in range(self.nw)
                    if (u.mask >> (64 * i)) & ((1 << 64) - 1)
                ]
                if u != self.tail
                else []
            )
        assert sum(len(u.ph) for u in self.nodes + [self.tail]) == 2 * len(self.Q)
        if validate and not self.mono:
            from budget import descendants

            def support(v):
                return int.from_bytes(
                    np.bitwise_or.reduce(v.tab.reshape(-1, self.nw), axis=0).tobytes(),
                    "little",
                ) | int.from_bytes(
                    np.bitwise_or.reduce(v.ph, axis=0).tobytes(), "little"
                )

            owners = {v: support(v) for v in self.nodes + [self.tail]}
            for u in self.nodes:
                assert all(self.base[self.det[i]] <= u.done for i in u.known)
                inside = set(descendants(u))
                for v in self.nodes + [self.tail]:
                    if v not in inside:
                        assert not (owners[v] & u.mask)

    def decode(self, W):
        x = np.unpackbits(W.view(np.uint8), axis=1, bitorder="little")
        return np.column_stack(
            [
                m.decode_batch(
                    np.ascontiguousarray(x[:, ids[:-1]]), enable_correlations=True
                )[:, 0]
                != x[:, ids[-1]]
                for m, ids in zip(self.dec, self.ids)
            ]
        )
