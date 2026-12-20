import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from budget import Costs, descendants
from model import kind, layer, nbr
from schedule import Replay, best


def reference(m):
    a = sorted(
        (layer(x, y), x, y)
        for x in m.Q
        if x[3] == 0 and kind(x) == 2
        for y in nbr(x) & m.Q
    )
    with open(Path(__file__).parent / f"out/stream{m.d}_T{m.T}.csv", newline="") as f:
        order = [int(row["gate"]) for row in csv.DictReader(f)]
    assert sorted(order) == list(range(len(a)))
    seq = [
        (a[i][1][:3] + (b,), a[i][2][:3] + (b,)) for i in order for b in range(m.blocks)
    ]
    end = {q: i for i, e in enumerate(seq) for q in e}
    extra = defaultdict(list)
    for e in m.extra:
        extra[max(end[x] for x in e)].append(e)
    edges = [edge for i, e in enumerate(seq) for edge in [e] + extra[i]]
    r = Replay(m)
    for i, e in enumerate(edges):
        r.act(
            str(i),
            set(e) - r.started,
            [e],
            {q for q in e if q not in r.ports and len(r.done[q]) + 1 == len(r.ref[q])},
        )
    r.check()
    return r.peak


def order(m, roots):
    """Finish each segment before the next. Carry live sites through the join.
    The suffix starts with the same live set for any completed prefix order.
    For a large unpaired two-patch frontier try the two patch orders."""
    masks = {q: 1 << i for i, u in enumerate(roots) for q in u.S}
    assert set(masks) == m.Q and sum(len(u.S) for u in roots) == len(m.Q)
    req = masks.copy()
    for g in m.gates:
        for a, b in g:
            req[a] = req[b] = req[a] | req[b]
    c = Counter(masks.values())
    c.subtract(Counter(req[q] for q in m.Q - m.output))

    def local(group, earlier):
        n = len(group)
        assert 0 < n <= 20
        mask = sum(1 << i for i in group)
        keep = mask | earlier
        live = np.zeros(1 << n, np.int32)
        for key, val in c.items():
            if key & keep == key:
                z = sum(1 << j for j, i in enumerate(group) if key >> i & 1)
                live[z] += val
        for i in range(n):
            x = live.reshape(-1, 2, 1 << i)
            x[:, 1] += x[:, 0]
        peak = np.full(1 << n, 999999, dtype=np.int32)
        peak[0] = live[0]
        choice = np.zeros(1 << n, dtype=np.int32)
        indexes = np.arange(1 << n, dtype=np.int32)
        pop = np.bitwise_count(indexes)
        for k in range(1, n + 1):
            ix = indexes[pop == k]
            for j, i in enumerate(group):
                z = ix[ix & (1 << j) != 0]
                w = z ^ (1 << j)
                v = np.maximum(peak[w], live[w] + best(roots[i])[0])
                y = v < peak[z]
                peak[z[y]] = v[y]
                choice[z[y]] = j
        ans = []
        k = (1 << n) - 1
        while k:
            j = int(choice[k])
            ans.append(roots[group[j]])
            k ^= 1 << j
        return int(peak[-1]), ans[::-1]

    seq = []
    total = before = 0
    for seg in sorted({u.seg for u in roots}):
        group = [i for i, u in enumerate(roots) if u.seg == seg]
        if len(group) <= 16:
            cost, part = local(group, before)
        else:
            assert m.blocks >= 2
            options = []
            for blocks in (range(m.blocks), reversed(range(m.blocks))):
                visited = before
                rows = []
                bound = 0
                for b in blocks:
                    sub = [i for i in group if roots[i].block == b]
                    if not sub:
                        continue
                    x, y = local(sub, visited)
                    bound = max(bound, x)
                    visited |= sum(1 << i for i in sub)
                    rows += y
                options.append((bound, rows))
            cost, part = min(options, key=lambda x: x[0])
        seq += part
        total = max(total, cost)
        before |= sum(1 << i for i in group)
    return total, seq


def replay(m, roots):
    peak, seq = order(m, roots)
    r = Replay(m)

    def visit(u):
        old = set(r.live)
        assert old.isdisjoint(u.S)
        for v in best(u)[1]:
            visit(v)
        r.act(
            f"region {u.i}",
            set() if u.children else u.S,
            [e for g in u.gates for e in g],
            set(u.meas),
        )
        assert r.live == old | (u.S - u.done)
        assert all(m.base[m.det[i]] <= u.done for i in u.known)

    assert [u.seg for u in seq] == sorted(u.seg for u in seq)
    for u in seq:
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
            r.act("attach", set(), edges, set())
        r.act(
            "release", set(), [], {q for q in r.live - r.ports if r.done[q] == r.ref[q]}
        )
    r.check()
    assert r.peak == peak
    return r, [u.i for u in seq]


def fit(m, cap):
    """Use only check distributions and replayed resource costs. No LERs."""
    budget = m.blocks * m.T * (3 * (m.d + 2) * (m.d + 1) + 1)
    target = budget * 0.993
    C = Costs(m)
    roots = []
    cuts = [[99999, 1.0] for _ in m.nodes]
    history = []
    finished = False

    def merged(add):
        return sorted(
            [v for v in roots if not any(v in u.children for u in add)] + list(add),
            key=lambda v: v.i,
        )

    def step(add):
        nonlocal roots, finished
        if not add:
            return
        roots = merged(add)
        for u in roots:
            C.prepare(u)

        def cost(k, f):
            return float(
                sum(
                    C.zero[u]
                    if u not in add
                    else C.attempt[u]
                    / (
                        C.dist[u][:k].sum()
                        + (f * C.dist[u][k] if k < len(C.dist[u]) else 0)
                    )
                    for u in roots
                )
            )

        k = 0
        f = 1.0
        while cost(k, 1) > target:
            k += 1
            assert k <= max(len(u.ids) for u in add)
        if k:
            a, b = 0.0, 1.0
            for _ in range(60):
                f = (a + b) / 2
                if cost(k, f) > target:
                    a = f
                else:
                    b = f
            f = b
            finished = True
        for v in add:
            cuts[v.i] = [k, f]
        history.append(
            dict(
                added=[u.i for u in add],
                cut=[k, f],
                expected=cost(k, f),
                checks=sum(len(u.known) for u in roots),
            )
        )

    for stage in range(4):
        add = [u for u in m.nodes if u.stage == stage]
        if stage == 3 and order(m, merged(add))[0] > cap:
            add = [u for u in add if u.seg == 1]
            if not add or order(m, merged(add))[0] > cap:
                break
        step(add)
        if finished:
            break
    while not finished:
        options = []
        for seg, stage in [(s, t) for s in range(m.job.segs) for t in range(3, 7)]:
            add = [
                u
                for u in m.nodes
                if u.stage == stage
                and u.seg == seg
                and u.ids
                and set(u.children) <= set(roots)
            ]
            if not add:
                continue
            for size in range(len(add), 0, -1):
                for sub in combinations(add, size):
                    peak = order(m, merged(sub))[0]
                    if peak <= cap:
                        options.append(
                            (-sum(len(u.ids) for u in sub), peak, [u.i for u in sub])
                        )
                if size == len(add) and options:
                    break
            if options:
                break
        if not options:
            break
        step([m.nodes[i] for i in min(options)[2]])
    # If testing stops before boundary completion, complete these small regions unconditionally.
    active = [u.i for u in roots]
    for stage in (1, 2):
        roots = merged(
            [u for u in m.nodes if u.stage == stage and set(u.children) <= set(roots)]
        )
    # No extra merge solely to keep the DP below a size guard.
    r, seq = replay(m, roots)
    assert sorted(
        v.i for u in roots for v in descendants(u) if cuts[v.i][0] < 99999
    ) == sorted(v.i for i in active for v in descendants(m.nodes[i]))
    assert all(cuts[u.i] == [99999, 1.0] for u in m.nodes if u.stage == 7)
    assert all(len({max(0, (q[2] - 1) // 4) for q in u.S}) == 1 for u in roots)
    assert not any(
        m.det[idx][2] % 4 in (0, 1) and m.det[idx][2] > 1
        for j in active
        for idx in m.nodes[j].known
    )
    assert history[-1]["expected"] <= target + 1e-7
    return dict(
        cost_histogram=C.histograms,
        peak=r.peak,
        cap=cap,
        budget=budget,
        ids=[u.i for u in roots],
        active=active,
        order=seq,
        history=history,
        cuts=cuts,
        trace=r.rows,
    )
