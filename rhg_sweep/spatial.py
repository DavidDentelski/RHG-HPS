"""Spatial post-selection in the two four-plane segments of the T=8 memory."""
from functools import lru_cache

import numpy as np

from .calibrated import geometry
from .sample import build, fill


# Results of the independent occupancy replay and analytical preparation check.
PLANS = {
    5: dict(name="x_first", levels=[3, 2], sections=[1, 2], checks=[40, 31],
            peak=135, expected_preps=893.919206, cuts=[[0, 1.0] for _ in range(6)]),
    7: dict(name="complete_x", levels=[4, 4], sections=[2, 2], checks=[71, 71],
            peak=253, expected_preps=1716.191865,
            cuts=[[0, 1.0] for _ in range(4)] + [[1, 1.0], [0, 1.0]]),
}


def partition(m, plan):
    """Assign each node exactly once, with the temporal seam outside all vetoes."""
    roots = []
    for segment, level in enumerate(plan["levels"]):
        row = m.levels[segment, level]
        assert len(row) == plan["sections"][segment]
        assert sum(len(u.known) for u in row) == plan["checks"][segment]
        assert all(u.stage == segment * 6 + level for u in row)
        roots.extend(row)
    assert sum(len(u.S) for u in roots) == len(m.Q)
    assert set().union(*(u.S for u in roots)) == m.Q
    inside = set(roots)
    for node in reversed(m.nodes):
        if node in inside:
            inside.update(node.children)
    joins = [u for u in m.nodes if u not in inside]
    assert joins[-1] is m.root and m.root.stage == 12 and all(u.children for u in joins)
    return roots, joins


@lru_cache(maxsize=1)
def setup(d):
    m = geometry(8, d, 0.003)
    return m, *partition(m, PLANS[d])


def evaluate(task):
    t, d, p, seed, n, cuts = task
    if (t, p) != (8, 0.003) or PLANS[d]["cuts"] != cuts:
        raise ValueError("Wrong spatial policy or geometry")
    m, roots, joins = setup(d)
    rng = np.random.default_rng(seed)
    words = np.zeros((n, m.nw), np.uint64)
    paid = np.zeros(n, np.int64)
    for node in roots:
        block, cost = build(m, node, n, rng, cuts)
        words ^= block
        paid += cost
    for node in joins + [m.tail]:
        fill(rng, node, words, p)
    assert np.all(paid >= len(m.Q))
    fails = m.decode(words)
    return dict(n=n, x=int(fails[:, 0].sum()), z=int(fails[:, 1].sum()),
                both=int(fails.all(axis=1).sum()), preps=int(paid.sum()),
                preps2=int(paid @ paid), max_preps=int(paid.max()))
