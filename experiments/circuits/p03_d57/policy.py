"""Budget-only fits. Inputs are the RHG check incidence, paths and pre-attachment tree."""

from math import prod
from layout import fit, replay
from budget import Costs, fresh_distribution, descendants


def groups(m):
    return [(s, b) for s in range(m.job.segs) for b in range(m.blocks)]


def slot(u):
    return u.seg, u.block


def relevant(m, i, target):
    q = m.det[i]
    if target is None:
        return any(v[q[3], q[2]] for v in m.job.maps)
    return m.job.maps[target][q[3], q[2]]


def prepare(m, cap):
    B = fit(m, cap)
    C = Costs(m)
    for i in B["active"]:
        C.prepare(m.nodes[i])
    assert not C.histograms and not B["cost_histogram"]

    def spent(v):
        k, f = B["cuts"][v.i]
        h = C.dist[v]
        return float(C.attempt[v] / (sum(h[:k]) + (h[k] * f if k < len(h) else 0)))

    g = groups(m)
    roots = m.root.children
    base = {slot(v): len(v.S) for v in roots}
    costs = {
        x: sum(spent(m.nodes[i]) for i in B["active"] if slot(m.nodes[i]) == x)
        for x in g
    }
    assert abs(sum(costs.values()) - B["history"][-1]["expected"]) < 1e-6
    B["segment_cost"] = [costs[x] for x in g]
    return B, C, costs, base


def aware(m, setup, target, same_tree=False, variant="alloc"):
    assert variant == "alloc" and not same_tree
    B, C, costs, base = setup
    g = groups(m)
    pieces = {slot(u): u for u in m.root.children}
    assert set(pieces) == set(g)
    weights = {}
    for x in g:
        active = {m.det[i][2] % 2 for i in pieces[x].known if relevant(m, i, target)}
        weights[x] = 1 if variant == "norm_only" else 1 + len(active)
    # At d>=7 only materialize the prefix required for the requested cost.
    if m.d == 5:
        for x in g:
            C.prepare(pieces[x])
    maxcost = {x: C.zero.get(pieces[x], float("inf")) for x in g}
    if same_tree:
        allowed = {v for i in B["active"] for v in descendants(m.nodes[i])}
        maxcost = {
            x: sum(C.zero[m.nodes[i]] for i in B["active"] if slot(m.nodes[i]) == x)
            for x in g
        }
    total = sum(costs.values())

    def assigned(x, z):
        return min(maxcost[x], base[x] + (costs[x] - base[x]) * weights[x] * z)

    lo, hi = 0.0, 2.0
    for _ in range(60):
        z = (lo + hi) / 2
        if sum(assigned(x, z) for x in g) > total:
            hi = z
        else:
            lo = z
    allot = [assigned(x, lo) for x in g]
    assert abs(sum(allot) - total) < 1e-6
    cuts = [[99999, 1.0] for u in m.nodes]
    active = []
    order_roots = []
    expected = []
    details = []
    for x, goal in zip(g, allot):
        row = []

        def merge(nodes):
            return sorted(
                [v for v in row if not any(v in u.children for u in nodes)] + nodes,
                key=lambda v: v.i,
            )

        pool = [
            v for v in m.nodes[:-1] if slot(v) == x and (not same_tree or v in allowed)
        ]

        def priority(v):
            if variant == "alloc":
                return []
            return [i for i in v.ids if relevant(m, i, target)]

        def mask_dist(u):
            high = priority(u)
            if not high:
                return C.dist[u]
            probs = fresh_distribution(
                u, m.p, weights=[1 + int(i in high) for i in u.ids]
            )
            p = probs / prod(C.pzero[w] for w in u.children)
            assert abs(sum(p) - 1) < 1e-9 and abs(p[0] - C.dist[u][0]) < 1e-9
            return p

        for stage in range(7):
            add = [v for v in pool if v.stage == stage]
            if not add:
                continue
            row = merge(add)
            for v in add:
                C.prepare(v)
            k, f = 0, 1.0
            amount = sum(C.zero[v] for v in row)
            if amount > goal + 1e-9:
                if variant in ("norm", "norm_only"):
                    from norm import normalized

                    dist, maps = normalized(m, C, add, priority)
                else:
                    dist = {u: mask_dist(u) for u in add}

                def charge(k, f):
                    return float(
                        sum(
                            C.zero[v]
                            if v not in add
                            else C.attempt[v]
                            / (
                                sum(dist[v][:k])
                                + (f * dist[v][k] if k < len(dist[v]) else 0)
                            )
                            for v in row
                        )
                    )

                k = 1
                while charge(k, 1.0) > goal + 1e-9:
                    k += 1
                    assert k <= max(map(len, dist.values()))
                a, b = 0.0, 1.0
                for _ in range(55):
                    f = (a + b) / 2
                    if charge(k, f) > goal:
                        a = f
                    else:
                        b = f
                f = b
                amount = charge(k, f)
            for v in add:
                cuts[v.i] = [
                    k,
                    f,
                    (maps[v] if variant in ("norm", "norm_only") else priority(v))
                    if k
                    else [],
                ]
            if k:
                break
        assert abs(amount - goal) < 1e-6
        expected.append(float(amount))
        details.append([x, weights[x], stage, k, float(f)])
        active.extend(v.i for v in row)
        for level in (1, 2):
            row = merge(
                [u for u in pool if u.stage == level and set(u.children) <= set(row)]
            )
        order_roots += row
    assert not C.histograms
    if same_tree:
        order_roots = [m.nodes[i] for i in B["ids"]]
    r, seq = replay(m, order_roots)
    if same_tree:
        assert seq == B["order"] and r.peak == B["peak"]
    assert r.peak <= B["cap"], (r.peak, B["cap"])
    assert abs(sum(expected) - total) < 1e-6
    return dict(
        peak=r.peak,
        cap=B["cap"],
        budget=B["budget"],
        ids=[v.i for v in order_roots],
        active=active,
        order=seq,
        trace=r.rows,
        cuts=cuts,
        segment_cost=expected,
        details=details,
    )


def verify(m, plan):
    assert sum(plan["segment_cost"]) <= plan["budget"]
    assert plan["peak"] <= plan["cap"]
    seen = set()
    for j in plan["active"]:
        u = m.nodes[j]
        assert len({(max(0, (q[2] - 1) // 4), q[3]) for q in u.S}) == 1
        for v in descendants(u):
            assert v not in seen
            seen.add(v)
            for i in v.known:
                assert m.base[m.det[i]] <= v.done
                t = m.det[i][2]
                assert t not in m.job.cross and not (t > 1 and t % 4 in (0, 1))
            if v.children:
                assert all(plan["cuts"][w.i][0] == 0 for w in v.children)
    assert seen == {u for u in m.nodes if plan["cuts"][u.i][0] != 99999}
