"""Frozen H study. --smoke never uses production seeds or production output."""
import os,sys,time,json,hashlib,math,multiprocessing as mp
from pathlib import Path
from collections import defaultdict
import numpy as np
from simulate import get, read
import inference
assert __debug__ and sys.version_info[:2]==(3,12)
BLOCK=25000
targets=read('targets.json')
bridge=read('bridge.json')
secret=Path('seed.txt').read_text().strip()
assert targets==[dict(key='H_d5_p3_T5',n=320000000,ty=arm) for arm in ('end','std')]
assert list(bridge)==['H_d5_p3_T5'] and not bridge['H_d5_p3_T5']['standard']
def jobs(smoke):
    seen=set()
    def seed(k,t,i,s):
        domain='H-d5-p3-T5-confirm-smoke' if smoke else 'H-d5-p3-T5-confirm-production/'+secret
        x=int.from_bytes(hashlib.sha256(f'{domain}/{k}/{t}/{i}/{s}'.encode()).digest()[:8],'big')
        assert x not in seen
        seen.add(x)
        return x
    for r in sorted(targets,key=lambda r:-r['n']):
        k,t,n=r['key'],r['ty'],r['n']
        assert n%BLOCK==0
        for i in range(2 if smoke else n//BLOCK):
            yield [k,t,i,513 if smoke else BLOCK,seed(k,t,i,'first'),seed(k,t,i,'OBC') if t=='paired' else None]
def prep():
    for r in targets:
        k,t=r['key'],r['ty']
        if t in ('std','paired'):get(k,True)
        if t!='std':get(k,False)
def sample(k,ty,n,s):
    m=get(k,ty=='std')
    w,q=m.sample(ty,n,s)
    return m.decode(w),q.astype(np.int64)
def worker(job):
    k,t,i,n,sa,sp=job
    if t=='paired':
        a,_=sample(k,'std',n,sa)
        b,q=sample(k,t,n,sp)
        x=b[:,:,0]
        h=np.bincount(x[:,0]+2*x[:,1]+4*x[:,2],minlength=8)
        if k[3]!='5':
            assert np.array_equal(x[:,0],x[:,1]) and np.array_equal(q[0],q[1])
        return [job,h.tolist(),int(a[:,0,0].sum()),q[:3].sum(axis=1).tolist(),(q[:3]**2).sum(axis=1).tolist(),int(((q[2]-q[1])**2).sum())]
    f,q=sample(k,t,n,sa)
    h=np.bincount(f[:,0,0]+2*f[:,0,1],minlength=4)
    return [job,h.tolist(),None,[int(q.sum())],[int((q*q).sum())],None]
def aggregate(records,smoke):
    left={(x[0],x[1],x[2]):x for x in jobs(smoke)}
    z={}
    for job,h,a,q,q2,diff in records:
        k,t,i,n,_,_=job
        assert left.pop((k,t,i))==job and min(h)>=0 and sum(h)==n
        paired=t=='paired'
        assert len(h)==(8 if paired else 4) and len(q)==len(q2)==(3 if paired else 1)
        assert all(u*u<=v*n and u>=n*int(k[-1])*(3*int(k[3])*(int(k[3])-1)+1) for u,v in zip(q,q2))
        if t=='std':assert q[0]==n*bridge[k]['budget']
        if paired:assert 0<=a<=n and diff>=0
        r=z.setdefault((k,t),dict(n=0,hist=[0]*len(h),A=0,sums=[0]*len(q),squares=[0]*len(q2),BC_diff2=0))
        r['n']+=n;r['A']+=a or 0;r['BC_diff2']+=diff or 0
        for label,val in [('hist',h),('sums',q),('squares',q2)]:
            r[label]=[a+b for a,b in zip(r[label],val,strict=True)]
    assert not left
    masks=np.array([[0,0],[1,0],[0,1],[1,1]],np.int64)
    def cost(r,i=0):
        n=r['n'];s=r['sums'][i];u=r['squares'][i]
        se=math.sqrt((n*u-s*s)/(n*n*(n-1)))
        return dict(mean=s/n,upper95=s/n+1.96*se)
    def compare(p,a):
        x,y=np.array(p['hist']),np.array(a['hist'])
        r={}
        for j,label in enumerate(['X-Z','Z-X']):
            r[label]=inference.product(int(x@masks[:,j]),p['n'],int(y@masks[:,j]),a['n'])
        r['generators']=inference.generator(masks,x,masks,y)
        return r
    result=dict(smoke=smoke,main={},followup={})
    for key,v in bridge.items():
        a=v['standard'] or z[key,'std']
        ps={}
        for ty,u in v['selected'].items():
            if 'hist' in u:p=dict(u,source_kind='archive')
            else:
                raw=z[key,ty]
                p=dict(raw,**cost(raw),peak=u['peak'],source_kind='new')
            p['resource_pass']=p['upper95']<=v['budget'] and p['peak']<=v['cap']
            p['vs_standard']=compare(p,a)
            ps[ty]=p
        result['main'][key]=dict(standard=a,policies=ps,budget=v['budget'],cap=v['cap'])
        if (key,'paired') in z:
            r=z[key,'paired'];n=r['n']
            def count(mask):return sum(w for i,w in enumerate(r['hist']) if i&mask==mask)
            failures=dict(A=r['A'],O=count(1),B=count(2),C=count(4))
            effects={k:inference.product(failures['C'],n,failures[k],n,both=None if k=='A' else count({'O':5,'B':6}[k])) for k in 'AOB'}
            p=read('frozen/'+key+'.json')['policies']['paired']
            costs={x:dict(**cost(r,i),peak=p['original' if i==0 else 'base']['peak']) for i,x in enumerate('OBC')}
            costs['A']=dict(mean=v['budget'],peak=v['cap'])
            result['followup'][key]=dict(**r,failures=failures,C_vs=effects,costs=costs,
                    resource_pass=all(costs[x]['upper95']<=v['budget'] and costs[x]['peak']<=v['cap'] for x in 'OBC'))
    assert not result['followup'] and list(result['main'])==['H_d5_p3_T5'] and list(result['main']['H_d5_p3_T5']['policies'])==['end']
    return result
def clean(obj):
    if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [clean(v) for v in obj]
    return None if isinstance(obj,float) and not math.isfinite(obj) else obj
def main():
    assert sys.argv[1:] in (['--smoke'],['--confirm'],['--plan'])
    todo=list(jobs(False))
    assert len(todo)==25600 and sum(j[3] for j in todo)==640000000
    if sys.argv[1]=='--plan':
        print('PASS production plan',len(todo),'blocks,',sum(1+(x[1]=='paired') for x in todo),'unique seeds')
        return
    smoke=sys.argv[1]=='--smoke'
    if smoke:todo=list(jobs(True))
    else:
        assert Path('smoke.json').exists() and len(read('smoke.json'))==2
        assert read('smoke_results/summary.json')['smoke'] is True
    folder=Path('smoke_results' if smoke else 'results')
    folder.mkdir()
    (folder/'plan.json').write_text(json.dumps(dict(smoke=smoke,master='smoke' if smoke else secret,targets=targets,blocks=len(todo))))
    prep()
    start=time.monotonic()
    workers=min(2 if smoke else 192,len(os.sched_getaffinity(0)))
    with (folder/'blocks.jsonl').open('x') as log,mp.get_context('fork').Pool(workers) as pool:
        for i,row in enumerate(pool.imap_unordered(worker,todo,chunksize=2),1):
            print(json.dumps(row,separators=(',',':')),file=log)
            if i%500==0 or i==len(todo):
                log.flush()
                print(i,len(todo),round(time.monotonic()-start,1),*row[0][:2],flush=True)
    with (folder/'blocks.jsonl').open() as f:
        summary=clean(aggregate((json.loads(line) for line in f),smoke))
    (folder/'summary.json').write_text(json.dumps(summary,allow_nan=False))
    print('Validated summaries for',len(summary['main']),'main settings and',len(summary['followup']),'paired cases',flush=True)
if __name__=='__main__':main()
