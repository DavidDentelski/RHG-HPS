"""Frozen simulator for the gap comparison. No provisioning or network code."""
import gc, hashlib, io, json, os, sys, time, zipfile
from pathlib import Path
from functools import lru_cache
from itertools import chain
from multiprocessing import get_context
import numpy as np
from joint import Sample
from model import Model
from gaps import Fast, Face, phase, score

if not __debug__ or sys.version_info[:2]!=(3,12):
    raise RuntimeError('Python 3.12 with assertions required')
BATCH=25_000
K=63
PLAN=json.loads(Path('locked.json').read_text())
with zipfile.ZipFile('frozen.zip') as z:
    META=json.loads(z.read('metadata.json'))
    assert sorted(META)==sorted(PLAN) and len(PLAN)==72
POLICIES=('count','exp_count','frozen','partial')
def seed(master,name,kind,i,j=0):
    src=f'gap-v1|{master}|{name}|{kind}|{i}|{j}'
    return int.from_bytes(hashlib.sha256(src.encode()).digest()[:8],'little')

def jobs(master,local):
    """No pilot imports. Separate physical and reference seeds, including both segments."""
    for name,row in sorted(PLAN.items(),key=lambda kv:-kv[1]['nh']):
        nh,ns,g=row['nh'],row['ns'],row['groups']
        assert nh%BATCH==ns%BATCH==0 and g%8==0
        assert bool(ns)==bool(g)==(row['segment_peak']<=row['cap'])
        if local:
            nh=ns0=192
            ns=ns0 if ns else 0
            g=2 if g else 0
        for kind,num,chunk in [('h',nh,BATCH),('p',ns,BATCH),('r',g,4)]:
            for i,start in enumerate(range(0,num,chunk)):
                ids=tuple(seed(master,name,kind,i,j) for j in range(len(META[name]['alpha']) if kind=='r' else 1))
                yield name,kind,i,min(chunk,num-start),ids

def verify_plan(tasks,local):
    ss=[s for *_,ids in tasks for s in ids]
    assert len(set(ss))==len(ss)
    assert len(set(t[:3] for t in tasks))==len(tasks)
    totals=[sum(n for _,k,_,n,_ in tasks if k==ty) for ty in 'hpr']
    refs=sum(n*K*len(ss0) for _,k,_,n,ss0 in tasks if k=='r')
    assert totals==([72*192,45*192,90] if local else [922050000,141875000,7144])
    assert refs==(6804 if local else 542808)
    return ss

def init(name):
    row=PLAN[name]
    m=Model(row['d'],row['T'],p=row['rate']/1000)
    assert [hashlib.sha256(str(c).encode()).hexdigest() for c in m.circs]==row['ps']
    with zipfile.ZipFile('frozen.zip') as z, np.load(io.BytesIO(z.read(name+'.npz')),allow_pickle=False) as f:
        arrays={int(i[1:]):f[i] for i in f.files}
    arms=[{i:tab[j] for i,tab in arrays.items()} for j in range(4)]
    assert all(i<len(m.nodes) and m.nodes[i].stage<7*len(m.sizes) for i in arrays)
    return Sample(m,arms),Sample(m,[{}])

def graphs(m):
    if m.T<8:
        result=[[Fast(m,j) for j in (0,1)]]
    else:
        assert m.d==5 and 9<=m.T<=11
        first=Model(m.d,m.T-4,p=m.p)
        assert all(first.det[i]==m.det[i] for i in m.root.children[0].known)
        b=phase(m)
        result=[[Fast(first,j) for j in (0,1)],[Face(b,j,m.root.children[1]) for j in (0,1)]]
    for j,gs in enumerate(result):
        assert set(gs[0].vv+gs[1].vv)==set(m.levels[j,6][0].known)
    return result

# On a large Linux host preload models once before fork. All worker draws use explicit seeds.
cache={}
@lru_cache(1)
def samples(name):
    if name in cache: return cache[name]
    return init(name)

@lru_cache(1)
def segment_graphs(name):
    gc.collect()
    return graphs(samples(name)[0].m)

def histogram(f,q):
    words=f.transpose(1,0,2).reshape(len(f[0]),8).astype(np.int64)@(1<<np.arange(8))
    return dict(hist=np.bincount(words,minlength=256),q=q.sum(1),q2=(q.astype(np.int64)**2).sum(1))

def compute(task):
    name,kind,i,n,ss=task
    h,p=samples(name)
    if kind=='h':
        w,q=h.draw(n,ss[0])
        f=h.decode(w,verify=(i==0))
        return histogram(f,q)
    gs=segment_graphs(name)
    def raw(num,s):
        w,q=p.draw(num,s)
        assert (q==len(p.m.Q)).all()
        return w
    if kind=='p':
        w=raw(n,ss[0])
        f=p.decode(w)[0]
        # All n proposals enter the denominator. Only failures have nonzero weight.
        select=f.any(axis=1)
        x=w[0].view(np.uint8)[select]
        return dict(F=f[select],scores=np.stack([score(x,g)[:,:4] for g in gs],axis=1))
    assert kind=='r' and len(gs)==len(ss)
    return dict(refs=np.stack([score(raw(n*K,s)[0].view(np.uint8),g)[:,:4] for g,s in zip(gs,ss)],axis=1))

def token(task):
    name,kind,i,n,ss=task
    return f'{name}.{kind}.{i:05d}'

def signature(task):
    return hashlib.sha256(json.dumps(task).encode()).hexdigest()

def worker(task):
    path=DEST/(token(task)+'.npz')
    start=time.process_time()
    data=compute(task)
    data.update(n=task[3],key=signature(task),cpu=time.process_time()-start)
    stage=path.with_suffix('.part')
    with stage.open('xb') as f: np.savez_compressed(f,**data)
    stage.replace(path)
    return token(task)

def run(dest,master,workers,local=True):
    global DEST
    DEST=Path(dest)
    tasks=list(jobs(master,local))
    verify_plan(tasks,local)
    DEST.mkdir(parents=True,exist_ok=False)
    if not local:
        assert master==Path('production_seed.txt').read_text().strip()
        for name in PLAN: cache[name]=init(name)
        gc.collect()
    started=time.monotonic()
    with get_context('fork').Pool(workers) as pool:
        for i,tag in enumerate(pool.imap_unordered(worker,tasks,chunksize=1),1):
            if i%1000==0 or i==len(tasks):
                print(i,len(tasks),round(time.monotonic()-started,1),tag,flush=True)
    return tasks

