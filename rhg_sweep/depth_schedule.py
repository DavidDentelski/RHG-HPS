"""Exact wire replay for even depths, adapted from RHG_Depth_Checks."""
import csv
import io
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from .model import nbr
from .schedule import Replay, best


def start(m):
    r = Replay(m)
    r.ports = {q for q in m.ports if q[2] == m.T - 1}
    return r


def stream(m, axis=0, sign=1):
    """Repeat the archived d=9 interior two-plane sweep across the lattice.
    At each even plane include both temporal interfaces, preceding odd-plane
    Y gates and following odd-plane X gates. Preserve all wire precedences.
    """
    edges = [e for g in m.gates for e in sorted(g)]
    groups = []
    wires = {}
    for i, (a,b) in enumerate(edges):
        z = a[2]
        if z % 2:
            z = b[2] if a[2] != b[2] else z + (1 if a[1] != b[1] else -1)
        groups.append(min(m.T-2, z))
        for x in (a,b):
            wires.setdefault(x, []).append(i)
    done = set()
    order = []

    def take(i):
        if i in done:
            return
        for x in edges[i]:
            ids = wires[x]
            k = ids.index(i)
            if k:
                take(ids[k-1])
        order.append(i)
        done.add(i)

    def key(i):
        a,b = edges[i]
        return groups[i], sign*(a[axis]+b[axis]), a[1-axis]+b[1-axis], a[2]
    for i in sorted(range(len(edges)), key=key):
        take(i)
    return order


def replay_standard(m, order):
    edges = [e for group in m.gates for e in sorted(group)]
    assert sorted(order) == list(range(len(edges)))
    r = start(m)
    for i in order:
        e = edges[i]
        r.act(f"CZ {i}", set(e) - r.started, [e],
              {q for q in e if q not in r.ports and len(r.done[q])+1 == len(r.ref[q])})
    r.check()
    return r


def standard(m):
    if m.d == 9:
        # Repeat/drop a steady-state two-plane sweep of the existing compact
        # d=9 reference, translating coordinates, then replay every gate.
        base = 10 if m.T == 10 else 14
        with ZipFile(Path(__file__).resolve().parents[1] / "RHG_Depth_Checks.zip") as z:
            data = z.read(f"RHG_Depth_Checks/traces/T{base}_d9.csv")
        rows = list(csv.DictReader(io.StringIO(data.decode())))
        edges = [e for g in m.gates for e in sorted(g)]
        if m.T == base:
            order = [int(row["operation"].split()[1]) for row in rows]
        else:
            from .depth_model import Model
            ref = Model(9, base, True)
            original = [e for g in ref.gates for e in sorted(g)]
            ids = {edge: i for i, edge in enumerate(edges)}
            order = []
            for t in range(0, m.T-2, 2):
                source = 0 if t==0 else 10 if t==m.T-4 else 4
                for row in rows:
                    plane = int(row["first_plane"])
                    if (0 if plane < 3 else min(10, plane-1)) != source:
                        continue
                    e = original[int(row["operation"].split()[1])]
                    order.append(ids[tuple((x,y,z+t-source) for x,y,z in e)])
        r = replay_standard(m, order)
        assert r.peak == 244
        return r
    return replay_standard(m, stream(m, 1, 1))


def append_plain(r, m):
    # Allocate on demand, honouring the standard order inside the two new planes.
    # Consume the pre-existing interface as soon as each edge becomes available.
    def through(x, y):
        while r.ref[x][len(r.done[x])] != y:
            connect(x, r.ref[x][len(r.done[x])])

    def connect(x, y):
        through(x, y)
        through(y, x)
        pair = {x, y}
        release = {
            z for z in pair if z not in r.ports and len(r.done[z]) + 1 == len(r.ref[z])
        }
        r.act(f"Plain CZ {x} {y}", pair - r.started, [(x, y)], release)

    for q in sorted(r.live) + sorted(m.remainder.S):
        while len(r.done[q]) < len(r.ref[q]):
            connect(q, r.ref[q][len(r.done[q])])


def sections(m, levels):
    return [u for part, l in enumerate(levels) for u in m.levels[part, l]]


def plan(m, levels):
    roots = sections(m, levels)
    n = len(roots)
    masks = {q: 1 << i for i, u in enumerate(roots) for q in u.S}
    if m.T % 4:
        masks.update({q: 1 << n for q in m.remainder.S})
    req = masks.copy()
    for g in m.gates:
        for a, b in g:
            req[a] = req[b] = req[a] | req[b]
    assert all((req[q] & (1 << n)) == 0 or (q[2] >= m.T - 3) for q in m.Q)


    c = Counter(masks.values())
    c.subtract(Counter(a for q, a in req.items() if q not in m.ports or q[2] != m.T-1))

    def live(k):
        return sum(w for a, w in c.items() if a & k == a)

    @lru_cache(None)
    def opt(k):
        if k + 1 == 1 << n:
            return 0, 0, ()
        candidates = []
        first_missing = (k ^ (k+1)).bit_length()-1
        for i, u in enumerate(roots):
            if k >> i & 1:
                continue
            # Avoid exponential search over 32 roots. In large layouts
            # finish each segment before building the next.
            if n > 12 and u.stage // 6 != roots[first_missing].stage // 6:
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
    assert len(r.live) == len(r.ports) and r.peak == peak
    if m.T % 4:
        append_plain(r, m)
    r.check()
    return r, [u.i for u in order]
