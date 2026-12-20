"""Independent paired-basis batches for the prefix study."""
from functools import lru_cache
from hashlib import sha256

import rhg_sweep
import numpy as np
from prefix_model import Model, build, fill, sections, weight
from prefix_cost import descendants


@lru_cache(2)
def geometry(t,d,rate,arm,levels,hashes):
    std = arm == 'std'
    m = Model(d+2 if std else d,t,mono=std,p=rate/1000)
    assert tuple(sha256(str(c).encode()).hexdigest() for c in m.circs)==hashes
    roots = [] if std else list(sections(m,levels))
    inside = {u for root in roots for u in descendants(root)}
    if roots:
        assert sum(len(r.S) for r in roots)==len(m.Q)
        assert set.union(*(set(r.S) for r in roots))==m.Q
    joins = [u for u in m.nodes if u not in inside]+[m.tail]
    return m,roots,joins,inside


def evaluate(a,arm,n,seed,check=False):
    assert arm in ('ps','std')
    m,roots,joins,inside = geometry(a['T'],a['d'],a['rate'],arm,tuple(a['levels']),tuple(a[arm]))
    rng = np.random.default_rng(seed)
    words = np.zeros((n,m.nw),np.uint64)
    paid = np.full(n,len(m.Q) if m.mono else 0,np.int64)
    for u in roots:
        w,c = build(m,u,n,rng,a['cuts'])
        words ^= w
        paid += c
    for u in joins:
        fill(rng,u,words,m.p)
    assert paid.min()>=len(m.Q)
    if check:
        assert all(weight(u,words).max()<=a['cuts'][u.stage][0] for u in inside if u.known)
    f = m.decode(words)
    x,z = map(int,f.sum(0))
    return dict(n=n,x=x,z=z,both=int(f.all(1).sum()),preps=int(paid.sum()),
                preps2=int(paid@paid),max_preps=int(paid.max()))
