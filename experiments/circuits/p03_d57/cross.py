"""GHZ allocation-only cross test, including strict matched controls."""

import sys, json, time, hashlib
from pathlib import Path
import numpy as np
from common import save, meta, seedof
from circuit import ghz
from model import Model
from checks import wirecheck
from layout import reference, replay
from policy import prepare, aware, verify, groups, slot, relevant
from paired import joint
from sample import fill
from budget import descendants
from norm import score


def fixed(m, setup, t):
    B, C, costs, base = setup
    g = groups(m)
    root = {slot(u): u for u in m.root.children}
    weights = {
        x: 1 + len({m.det[i][2] % 2 for i in root[x].known if relevant(m, i, t)})
        for x in g
    }
    nodes = {x: [m.nodes[j] for j in B["active"] if slot(m.nodes[j]) == x] for x in g}
    assert all(nodes.values())
    cuts = [z.copy() for z in B["cuts"]]
    low = {x: sum(C.attempt[v] for v in nodes[x]) for x in g}
    high = {x: sum(C.zero[v] for v in nodes[x]) for x in g}

    def budget(x, z):
        return max(
            low[x], min(high[x], base[x] + (costs[x] - base[x]) * weights[x] * z)
        )

    total = sum(costs.values())
    a, b = 0.0, 2.0
    for _ in range(65):
        z = (a + b) / 2
        if sum(budget(x, z) for x in g) > total:
            b = z
        else:
            a = z
    amounts = []
    details = []
    for x in g:
        goal = budget(x, a)

        def cost(k, f):
            return sum(
                C.attempt[v]
                / (
                    sum(C.dist[v][:k])
                    + (f * C.dist[v][k] if k < len(C.dist[v]) else 0.0)
                )
                for v in nodes[x]
            )

        k = 0
        f = 1.0
        while cost(k, 1.0) > goal + 1.0e-8:
            k += 1
            assert k <= max(len(C.dist[v]) for v in nodes[x])
        if k:
            l, r = 0.0, 1.0
            for _ in range(58):
                y = (l + r) / 2
                if cost(k, y) > goal:
                    l = y
                else:
                    r = y
            f = r
        for v in nodes[x]:
            cuts[v.i] = [k, f]
        amounts.append(float(cost(k, f)))
        details.append((x, weights[x], float(low[x]), float(high[x]), k, float(f)))
    assert abs(sum(amounts) - total) < 1e-5
    p = {k: B[k] for k in ("active", "ids", "peak", "order", "cap", "budget", "trace")}
    p.update(cuts=cuts, segment_cost=amounts, details=details)
    rr, seq = replay(m, [m.nodes[i] for i in p["ids"]])
    assert rr.rows == B["trace"] and seq == B["order"] and rr.peak == B["peak"]
    assert all(
        cuts[i] == B["cuts"][i] for i in range(len(cuts)) if i not in B["active"]
    )
    return p


def buildplans(d, p):
    j = ghz()
    A = Model(j, d + 2, p, True)
    cap = reference(A)
    wirecheck(A)
    A.faults(True)
    m = Model(j, d, p)
    wirecheck(m)
    setup = prepare(m, cap)
    B = setup[0]
    plans = {"A": {"peak": cap, "budget": len(A.Q), "segment_cost": [len(A.Q)]}, "B": B}
    for k, label in enumerate(["XXX", "ZZI", "IZZ"]):
        plans[label] = aware(m, setup, k, variant="alloc")
        plans["matched_" + label] = fixed(m, setup, k)
    for a, plan in plans.items():
        if a == "A":
            continue
        verify(m, plan)
        assert plan["budget"] == len(A.Q) and plan["peak"] <= cap
        assert abs(sum(plan["segment_cost"]) - sum(B["segment_cost"])) < 1.0e-5
        assert all(len(c) == 2 or c[2] == [] for c in plan["cuts"])
    return A, m, plans


def slim(plans):
    return {a: {k: v for k, v in p.items() if k != "trace"} for a, p in plans.items()}


def ps_sample(m, plan, n, rng, check=False):
    W, Q = joint(m, [plan], n, rng)
    W, Q = W[0], Q[0]
    if check:
        for idx in plan["active"]:
            for u in descendants(m.nodes[idx]):
                cut = plan["cuts"][u.i]
                assert score(u, W, cut).max() <= cut[0]
    return W, Q
