"""Frozen node tests on the original native circuits. Sample only PS arms."""
from functools import lru_cache
from hashlib import sha256
import rhg_sweep
from rhg_sweep.model import Model as Short
from rhg_sweep.depth_model import Model as Long
from prefix_model import Model as Prefix, build, fill, weight
from prefix_cost import descendants
import numpy as np


@lru_cache(1)
def geometry(t,d,p,order,tests,hashes):
    cls=Prefix if t%4 else Short if t<=8 else Long
    m=cls(d,t,p=p/1000)
    assert tuple(sha256(str(c).encode()).hexdigest() for c in m.circs)==hashes
    roots=[m.nodes[i] for i in order]
    inside={u for root in roots for u in descendants(root)}
    assert sum(len(u.S) for u in roots)==len(m.Q)==len(set.union(*(u.S for u in roots)))
    assert {i for i,k,f in tests}<={u.i for u in inside}
    joins=[u for u in m.nodes if u not in inside]
    assert all(u.children for u in joins)
    # As in the timing pilot, relabel only after circuit and fault compilation.
    cuts=[(100000,1.) for u in m.nodes]
    for u in m.nodes:
        u.stage=u.i
    for i,k,f in tests:
        cuts[i]=(k,f)
    return m,roots,joins+[m.tail],cuts


def evaluate(a,arm,n,seed,check=False):
    assert arm=='ps'
    tests=tuple((int(i),k,f) for i,(k,f) in a['tests'].items())
    m,roots,joins,cuts=geometry(a['T'],a['d'],a['rate'],tuple(a['order']),tests,tuple(a['ps']))
    rng=np.random.default_rng(seed)
    w=np.zeros((n,m.nw),np.uint64)
    paid=np.zeros(n,np.int64)
    for u in roots:
        part,cost=build(m,u,n,rng,cuts)
        w^=part
        paid+=cost
    for u in joins:
        fill(rng,u,w,m.p)
    assert paid.min()>=len(m.Q)
    if check:
        for i,k,f in tests:
            assert weight(m.nodes[i],w).max()<=k
    failed=m.decode(w)
    x,z=map(int,failed.sum(0))
    return dict(n=n,x=x,z=z,both=int(failed.all(1).sum()),preps=int(paid.sum()),
                preps2=int(paid@paid),max_preps=int(paid.max()))
