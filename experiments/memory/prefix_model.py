"""First segment of 5, 6 or 7 planes. Adapted from RHG_Six_Plane_Pilot.
The two noisy-bulk tests use matched, basis-specific ideal temporal caps.
"""
import numpy as np
import stim
from collections import defaultdict
from functools import lru_cache
from rhg_sweep.model import Model as BaseModel, grid, kind, layer, nbr, Node
from rhg_sweep.sample import fill, weight
from rhg_sweep.schedule import best
from rhg_sweep.depth_schedule import start


class Model(BaseModel):
    def __init__(self, d, T, mono=False, p=0.005, validate=False):
        assert d in (5, 7, 9, 11)
        assert 5 <= T <= 15 and T % 4 in (1,2,3)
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
            sizes[0] += T % 4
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
                assert (
                    sum(map(len, self.root.gates))
                    == (len(roots) - 1) * len(self.ports) // 2
                )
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

    def circuit(self, j):
        # Same physical noisy slab for both tests. Terminate on even planes
        # for X and odd planes for Z. At odd T, X has two perfect planes
        # on both sides, Z one on each. Neither termination contributes noise.
        d = self.d
        P = self.p
        times = range(-2 + j, self.T + 1 + ((self.T+j) % 2))
        assert times[0] % 2 == times[-1] % 2 == j and len(times) % 2 == 1
        A, C = grid(d, times)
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
        L = {
            q
            for q in A
            if (q[0] == 1 and kind(q) == 1 if j == 0 else q[1] == 0 and kind(q) == 2)
        }
        assert len(L) == d * ((len(times)+1)//2) and L & self.big == self.L[j]
        c.append("OBSERVABLE_INCLUDE", [rec[x] for x in sorted(L)], 0)
        if self.validate:
            assert c.without_noise().count_determined_measurements() == len(C) + 1
        return c


    def decode(self, W):
        # Odd durations give unequal detector dimensions. Only the shared
        # detector prefix can be affected by noisy bulk locations.
        result = np.empty((len(W), 2), dtype=bool)
        for offset in range(0, len(W), 4096):
            x = np.unpackbits(W[offset:offset+4096].view(np.uint8), axis=1, bitorder="little")
            for j, decoder in enumerate(self.dec):
                syndrome = np.zeros((len(x), self.circs[j].num_detectors), np.uint8)
                syndrome[:, :self.m] = x[:, :self.m]
                result[offset:offset+len(x), j] = decoder.decode_batch(
                    syndrome, enable_correlations=True)[:, 0] != x[:, self.m+j]
        return result


def sections(m, levels):
    return [u for part, l in enumerate(levels) for u in m.levels[part, l + 1]]


def plan(m, levels):
    roots = sections(m, levels)
    n = len(roots)
    masks = {q: 1 << i for i, u in enumerate(roots) for q in u.S}
    assert set(masks) == m.Q
    req = masks.copy()
    for g in m.gates:
        for a, b in g:
            req[a] = req[b] = req[a] | req[b]
    assert all(req[q] < (1 << n) for q in m.Q)
    from collections import Counter

    c = Counter(masks.values())
    c.subtract(Counter(req[q] for q in m.Q if q not in m.ports or q[2] == 0))

    def live(k):
        return sum(w for a, w in c.items() if a & k == a)

    @lru_cache(None)
    def opt(k):
        if k + 1 == 1 << n:
            return 0, 0, ()
        candidates = []
        for i, u in enumerate(roots):
            if k >> i & 1:
                continue
            # Keep the startup advantage without enumerating all 2**24
            # interleavings. Finish each segment before starting the next.
            first = (k ^ (k+1)).bit_length()-1
            if u.stage // 7 != roots[first].stage // 7:
                break
            a, b, seq = opt(k | 1 << i)
            p = live(k) + best(u)[0]
            candidates.append((max(p, a), b + p, (i,) + seq))
        return min(candidates)

    peak, _, order = opt(0)
    return [roots[i] for i in order], peak


def replay_ps(m, levels):
    order, peak = plan(m, levels)
    r = start(m)

    def visit(u):
        old = set(r.live)
        assert old.isdisjoint(u.S)
        for v in best(u)[1]:
            visit(v)
        r.act(
            ("Build " if not u.children else "Merge ") + str(u.i),
            set() if u.children else u.S,
            [e for g in u.gates for e in g],
            set(u.meas),
        )
        assert r.live == old | (u.S - u.done)
        assert all((nbr(m.det[j]) & m.Q) <= u.done for j in u.known)

    seams = 0
    for u in order:
        visit(u)
        while True:
            nxt = {
                q: r.ref[q][len(r.done[q])]
                for q in r.live
                if len(r.done[q]) < len(r.ref[q])
            }
            edges = sorted((x, y) for x, y in nxt.items() if x < y and nxt.get(y) == x)
            if not edges:
                break
            r.act("Attach after " + str(u.i), set(), edges, set())
            seams += sum(x[2] != y[2] for x, y in edges)
        r.act(
            "Release after " + str(u.i),
            set(),
            [],
            {q for q in r.live - r.ports if r.done[q] == r.ref[q]},
        )
    assert seams == (len(levels) - 1) * len(r.ports)
    assert len(r.live) == len(r.ports)
    assert r.peak == peak

    r.check()
    return r, [u.i for u in order]



def accept(u, W, rng, policy):
    k, t = policy[u.stage]
    h = weight(u, W)
    return (h <= k) if t == 1 else (h < k) | ((h == k) & (rng.random(len(h)) < t))


def build(m, root, n, rng, policy):
    """Resample rejected rows recursively and charge every child attempt.
    Only the visible count is passed to the tie test. No terminal data enter it.
    """

    def take(u, n):
        sub = np.zeros((n, m.nw), np.uint64)
        paid = np.zeros(n, np.int64)
        pending = np.arange(n)
        attempts = 0
        while len(pending):
            attempts += 1
            if attempts > 100000:
                raise RuntimeError(
                    "Excessive rejections. Inspect the rate and PS policy."
                )
            size = len(pending)
            V = np.zeros((size, m.nw), np.uint64)
            if u.children:
                cost = np.zeros(size, np.int64)
                for v in u.children:
                    w, q = take(v, size)
                    V ^= w
                    cost += q
            else:
                cost = len(u.S)
            fill(rng, u, V, m.p)
            paid[pending] += cost
            if not u.known:
                sub[pending] = V
                break
            keep = accept(u, V, rng, policy)
            sub[pending[keep]] = V[keep]
            pending = pending[~keep]
        return sub, paid

    return take(root, n)
