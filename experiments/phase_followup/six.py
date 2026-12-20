"""Fixed six-case confirmation. Execute from the checksum-verified input directory."""
import os, time, sys, hashlib, json, secrets, multiprocessing as mp
from pathlib import Path
import simulate
import numpy as np
from inference import product
assert __debug__ and sys.version_info[:2]==(3,12)
N={'S_d5_p3_T5':9375000}
cases={c['key']:c for c in simulate.cfg['cases'] if c['key'] in N}
assert set(cases)==set(N) and simulate.cfg["p"]==.003
models={}
def prepare():
    for k,c in cases.items():
        a,p=simulate.get(k,True),simulate.get(k,False)
        models[k]=(a,p)
        f=p.info
        assert c['product']==f['products'][0]==('X-Z' if k.startswith('H') else 'X-Y')
        assert c['protocol']==('endpoint' if c['T']==5 else 'fixed')
        q=f['policies'][c['protocol']]
        b=q['base']
        assert (f['r'],f['T'],f['d'],f['budget'],f['cap'],b['peak'],b['expected'])==(3,c['T'],c['d'],c['budget_A'],c['peak_A'],c['peak_BC'],c['expected_BC'])
        assert c['active_regions'].keys()==b['regions'].keys()
        for i,r in c['active_regions'].items():
            v=b['regions'][i]
            assert [r['B'],r['C']]==v['rules'][:2] and r['conditional_pass']==v['accept']
            if r['segment']==1:
                assert r['C']==r['B'] and r['C']['k']==0 and r['C']['f']==1
        if c['T']==9:
            assert cases[k[:-1]+'5']['active_regions']=={i:r for i,r in c['active_regions'].items() if r['segment']==0}
        for m,t in [(a,'std'),(p,c['protocol'])]:
            w,_=m.sample(t,256,secrets.randbits(64))
            m.decode(w,check=True)
def run(job):
    k,i,n,sa,sp=job
    a,p=models[k]
    w,q=a.sample('std',n,sa)
    A=a.decode(w)[:,0,0]
    assert np.all(q[0]==cases[k]['budget_A'])
    w,q=p.sample(cases[k]['protocol'],n,sp)
    O,B,C=p.decode(w)[:,:,0].T
    if cases[k]['d']>5:
        assert np.array_equal(q[0],q[1]) and np.array_equal(w[0],w[1])
    # Histogram bit 0 is O, bit 1 B, bit 2 C. Keep all pairwise and triple intersections.
    hist=np.bincount(O+2*B+4*C,minlength=8)
    costs=q[:3].astype(np.int64)
    return [*job,int(A.sum()),hist.tolist(),costs.sum(1).tolist(),(costs**2).sum(1).tolist(),int(((costs[2]-costs[1])**2).sum())]
def jobs(seed,targets):
    used=set()
    def draw(k,i,s):
        x=int.from_bytes(hashlib.sha256(f'{seed}/{k}/{i}/{s}'.encode()).digest()[:8],'big')
        assert x not in used
        used.add(x)
        return x
    for k in targets:
        for i,start in enumerate(range(0,targets[k],25000)):
            yield k,i,min(25000,targets[k]-start),draw(k,i,'A'),draw(k,i,'OBC')
def summary(rows,seed,targets):
    expected={(j[0],j[1]):list(j) for j in jobs(seed,targets)}
    by={k:[] for k in targets}
    for row in rows:
        k,i,n,sa,sp,af,h,q,q2,d2=row
        assert expected.pop((k,i))==row[:5] and 0<=af<=n and sum(h)==n and min(h)>=0
        by[k].append(row)
    assert not expected
    report={}
    for k,records in by.items():
        c=cases[k]
        orig=models[k][1].info['policies'][c['protocol']]['original']
        n=sum(r[2] for r in records)
        assert n==targets[k]
        hist=[sum(r[6][i] for r in records) for i in range(8)]
        count=lambda m:sum(v for i,v in enumerate(hist) if i&m==m)
        fails=dict(A=sum(r[5] for r in records),O=count(1),B=count(2),C=count(4))
        intervals={x:product(fails['C'],n,fails[x],n,both=None if x=='A' else count({'O':5,'B':6}[x])) for x in 'AOB'}
        costs={'A':dict(mean=c['budget_A'],peak=c['peak_A'])}
        for j,x in enumerate('OBC'):
            total=sum(r[7][j] for r in records)
            ss=sum(r[8][j] for r in records)
            se=((ss-total**2/n)/(n*(n-1)))**.5
            costs[x]=dict(mean=total/n,upper95=total/n+1.96*se,peak=orig['peak'] if x=='O' else c['peak_BC'])
        diff=costs['C']['mean']-costs['B']['mean']
        se=((sum(r[9] for r in records)-n*diff**2)/(n*(n-1)))**.5
        report[k]=dict(n=n,product=c['product'],protocol=c['protocol'],failures=fails,hist_OBC=hist,C_vs=intervals,preparations=costs,C_minus_B=[diff,diff-1.96*se,diff+1.96*se])
    return report
def main(test):
    out=Path('results')
    out.mkdir()
    seed=secrets.token_hex(32) if test else json.loads(Path('original_plan.json').read_text())['seed']
    targets={k:26000 for k in N} if test else N
    (out/'plan.json').write_text(json.dumps(dict(test=test,seed=seed,shots=targets,block=25000),indent=2))
    prepare()
    todo=list(jobs(seed,targets))
    print('Decoding checks passed, starting',len(todo),'batches',flush=True)
    started=time.monotonic()
    with (out/'blocks.jsonl').open('x') as log,mp.get_context('fork').Pool(3 if test else min(192,len(os.sched_getaffinity(0)))) as pool:
        for j,row in enumerate(pool.imap_unordered(run,todo,chunksize=1),1):
            print(json.dumps(row,separators=(',',':')),file=log)
            if j%250==0 or j==len(todo):
                log.flush()
                print(j,len(todo),round(time.monotonic()-started,1),row[0],flush=True)
    rows=[json.loads(s) for s in (out/'blocks.jsonl').read_text().splitlines()]
    result=summary(rows,seed,targets)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print('Validated S follow-up',flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['--test'],['--confirm'])
    main(sys.argv[1]=='--test')
