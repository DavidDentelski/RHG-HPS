"""Outcome-blind grid calculation and schedule replay. No LER files are read."""
import csv, hashlib, json, itertools, io
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor
from rhg_sweep import schedule, depth_schedule, jobs
from rhg_sweep.model import Model as Short, nbr
from rhg_sweep.depth_model import Model as Long
from prefix_model import Model as Prefix, replay_ps, best, plan
from prefix_prepare import hashes, key
from prefix_cost import Costs, descendants

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs'/'saturation_v1_audit'
LOCK='4be2b5eb6de09cde737e1de47bedceaa3c989df2aa00d06c5b7b269d9bd2472b'
def check_rule():
    assert hashlib.sha256((ROOT/'FROZEN_POLICY.md').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==LOCK

def model(t,d,p,standard=False):
    cls=Prefix if t%4 else Short if t<=8 else Long
    return cls(d+2 if standard else d,t,mono=standard,p=p/1000)

def standard(m):
    if m.T in (4,8):
        return schedule.replay(m)
    if m.T%2:
        return depth_schedule.replay_standard(m,depth_schedule.stream(m,1,1))
    if m.T==6 and m.d==9:
        seq=[int(r['operation'].split()[1]) for r in csv.DictReader(
            (ROOT/'T6_d9.csv').read_text().splitlines())]
        return depth_schedule.replay_standard(m,seq)
    return depth_schedule.standard(m)

def indices(m):
    # Use the native circuits. Relabel tree stages only after circuit construction.
    if m.T%4==0:
        m.levels={(i,j+int(j>0)):v for (i,j),v in m.levels.items()}
        for i in range(m.T//4):
            m.levels[i,1]=m.levels[i,0]
        for u in m.nodes:
            i,j=divmod(u.stage,6)
            u.stage=i*7+j+int(j>0)

def verify(trace,m):
    assert sum(r['prepared'] for r in trace.rows)==len(m.Q)
    assert sum(r['CZ_count'] for r in trace.rows)==sum(map(len,m.gates))
    trace.check()

def audit(pair, *, rates=(3,4,5), output=OUT, costs=Costs, label=key):
    check_rule()
    assert rates[0] == 3  # build from the same reference geometry in every audit
    t,d=pair
    n=t//4
    B=t*(3*(d+2)*(d+1)+1)
    target=.993*B
    m=model(t,d,3)
    s=model(t,d,3,True)
    ref=standard(s)
    verify(ref,s)
    assert len(s.Q)==B
    cap=ref.peak
    sig={}
    for p in rates:
        if p!=3:
            m.set_rate(p/1000)
            s.set_rate(p/1000)
        sig[p]=(hashes(m),hashes(s))
    if t==4:
        # Keep both ports for the entire stand-alone resource, including after
        # the last veto. Its full tree has a fixed optimal child order.
        full=schedule.replay(m)
        verify(full,m)
    indices(m)
    cache={}
    def evaluate(roots,commit=False):
        if t==4:
            if not commit:
                return full.peak
            order=[]
            def walk(u):
                if u in roots:
                    order.append(u.i)
                else:
                    for v in best(u)[1]:
                        walk(v)
            walk(m.root)
            assert sorted(order)==sorted(u.i for u in roots)
            return full,order
        if not commit and roots in cache:
            return cache[roots]
        for i in range(n):
            m.levels[i,7]=tuple(u for u in roots if u.stage//7==i)
        if not commit:
            cache[roots]=plan(m,[6]*n)[1]
            return cache[roots]
        r,order=replay_ps(m,[6]*n)
        verify(r,m)
        assert r.peak==cache[roots]
        return r,order
    base=tuple(u for i in range(n) for u in m.levels[i,3])
    if evaluate(base)>cap:
        base=m.levels[0,2]+tuple(u for i in range(1,n) for u in m.levels[i,3])
    assert evaluate(base)<=cap
    def advance(roots):
        for i in range(n):
            for j in range(3,7):
                ready=[u for u in m.levels[i,j] if u.stage==7*i+j and u.ids
                       and all(v in roots for v in u.children)]
                opts=[]
                for k in range(len(ready),0,-1):
                    for sub in itertools.combinations(ready,k):
                        removed={v for u in sub for v in u.children}
                        new=tuple(sorted((*sub,*(u for u in roots if u not in removed)),key=lambda u:u.i))
                        peak=evaluate(new)
                        if peak<=cap:
                            opts.append((-sum(len(u.ids) for u in sub),peak,tuple(u.i for u in sub),new,sub))
                    if opts and k==len(ready):
                        break
                if opts:
                    return min(opts)[3:]
    for p in rates:
        m.p=p/1000  # conditional costs only, hashes already computed at each rate
        c=costs(m)
        rules={}
        log=[]
        def test(roots,new):
            for u in roots:
                assert len(u.ids)<=22,(t,d,p,u.i,len(u.ids))
                c.prepare(u)
            strict=float(sum(c.zero[u] for u in roots))
            log.append(dict(new=[u.i for u in new],strict=strict))
            if strict<=target:
                rules.update({u.i:(0,1.) for u in new if u.ids})
                return strict,True
            prior=sum(c.zero[u] for u in roots if u not in new)
            def price(k,f):
                def pay(u):
                    a=c.dist[u]
                    return c.attempt[u]/(a[:k].sum()+(a[k]*f if k<len(a) else 0))
                return float(prior+sum(pay(u) for u in new))
            k=next(j for j in range(1,2+max(len(u.ids) for u in new)) if price(j,1.)<=target+1e-9)
            lo,hi=0.,1.
            for _ in range(60):
                mid=(lo+hi)/2
                if price(k,mid)>target:
                    lo=mid
                else:
                    hi=mid
            rules.update({u.i:(k,hi) for u in new if u.ids and (len(u.ids)>k or len(u.ids)==k and hi<1.)})
            assert abs(price(k,hi)-target)<1e-7
            return price(k,hi),False
        roots=base
        for j in range(4):
            temp=tuple(u for i in range(n) for u in m.levels[i,min(j,2 if i==0 and base[0] in m.levels[0,2] and base[0] not in m.levels[0,3] else 3)])
            new=[u for u in temp if u.stage%7==j]
            if new:
                total,sat=test(temp,new)
                if not sat:
                    break
        while sat and total<target:
            add=advance(roots)
            if not add:
                break
            roots,new=add
            total,sat=test(roots,new)
        r,order=evaluate(roots,True)
        assert r.peak<=cap and total<=target+1e-7
        assert sum(len(u.S) for u in roots)==len(m.Q)==len(set.union(*(u.S for u in roots)))
        inside={v.i for u in roots for v in descendants(u)}
        assert set(rules)<=inside
        active=set()
        for i in rules:
            u=m.nodes[i]
            assert all((nbr(m.det[j]) & m.Q)<=u.done for j in u.known)
            active.update(u.known)
        a=dict(rule=LOCK,T=t,d=d,rate=p,budget=B,expected=total,peak=r.peak,cap=cap,
               roots=[u.i for u in roots],order=order,ps=sig[p][0],std=sig[p][1],
               tests=rules,checks=len(active),saturated=sat,steps=log,extensions=[z['new'] for z in log
               if any(m.nodes[k].stage%7>3 or m.nodes[k].stage%7==3 and m.nodes[k].stage//7==0
               and m.nodes[k] not in base for k in z['new'])])
        name=label(t,d,p)
        jobs.save_csv(output/(name+'.csv'),r.rows)
        (output/(name+'.json')).write_text(json.dumps(a,indent=2))
        print(name,r.peak,cap,round(total,2),a['extensions'],flush=True)
    best.cache_clear()
