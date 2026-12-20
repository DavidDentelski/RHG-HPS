"""No production jobs. Compare retries against a separate scalar implementation."""
import math, sys, os, csv, json, hashlib, time
from pathlib import Path
import numpy as np
import simulate as sim
from simulate import get,read
assert __debug__ and sys.version_info[:2]==(3,12)
# MT19937-64 reference recurrence. No C++ sampler state or cut mask is used.
def random64(key):
    mask=(1<<64)-1
    x=[key]
    for i in range(1,312):
        x.append((6364136223846793005*(x[-1]^(x[-1]>>62))+i)&mask)
    while True:
        for i in range(312):
            a=(x[i]&0xffffffff80000000)|(x[(i+1)%312]&0x7fffffff)
            x[i]=x[(i+156)%312]^(a>>1)^(0xb5026f5aa96619e9 if a&1 else 0)
            a=x[i]
            a^=(a>>29)&0x5555555555555555
            a^=(a<<17)&0x71d67fffeda60000
            a^=(a<<37)&0xfff7eee000000000
            yield a^(a>>43)
def reference(m,ty,n,seed):
    v=m.info
    rng=random64(seed)
    def uniform():return (next(rng)>>11)/2**53
    def skip():return int(math.log1p(-uniform())/math.log1p(-m.r))
    gap=skip()
    def mask(idx):return sum(1<<i for i in idx)
    def bits(a):return int.from_bytes(a.tobytes(),'little')
    nodes=[dict(ids=[],ch=[],cost=v['budget'])] if m.std else v['nodes']
    nodes=nodes+[dict(ids=[],ch=[],cost=0)]
    name="H_d%d_p%d_T%d"%(v['d'],v['r'],v['T'])+('_A' if m.std else '_P')
    with np.load('cache/'+name+'.npz',allow_pickle=False) as z:
        tab=[(z['g'+tag],z['p'+tag]) for tag in [str(i) for i in range(len(nodes)-1)]+['tail']]
    def fault(i):
        nonlocal gap
        g,p=tab[i];r=0
        while gap<len(g)+len(p):
            if gap<len(g):
                j=next(rng)
                while not j:j=next(rng)
                r ^= bits(g[gap,1+j%15])
            else:r ^= bits(p[gap-len(g)])
            gap+=1+skip()
        gap-=len(g)+len(p)
        return r
    def prepare(i,isroot):
        node=nodes[i]
        cost=0
        while True:
            w=0;cost+=node['cost']
            for c in node['ch']:
                wc,qc=prepare(c,False)
                cost+=qc;w^=wc
            w^=fault(i)
            if isroot or not w&mask(node['ids']):return w,cost
    def accept(w,ticket,r):
        if r is None:return True
        count=(w&mask(r['count'])).bit_count()
        return not w&mask(r['force_zero']) and (count<r['k'] or count==r['k'] and ticket<r['f'])
    cuts={}
    used=set()
    def mark(i):
        assert i not in used
        used.add(i)
        for c in nodes[i]['ch']:mark(c)
    if not m.std:
        q=v['policies'][ty]
        for i in sorted(map(int,q['base']['regions'])):
            mark(i)
            rules=q['base']['regions'][str(i)]['rules']
            if ty=='paired':
                prior=q['original']['regions'].get(str(i))
                rules=[prior['rules'][0] if prior else None]+rules
            cuts[i]=rules
    extra=sorted(set(range(len(nodes)))-used)
    h=4 if ty=='paired' else 1
    for _ in range(n):
        words=[0]*h;paid=[v['budget'] if m.std else 0]*h
        for i,rules in cuts.items():
            pending=set(range(h))
            while pending:
                w,cost=prepare(i,True);ticket=uniform()
                for j in list(pending):
                    paid[j]+=cost
                    if accept(w,ticket,rules[j]):
                        words[j]^=w;pending.remove(j)
        for i in extra:
            w=fault(i)
            words=[x^w for x in words]
        yield words,paid

def verify(m,ty,n,seed,full):
    w,q=m.sample(ty,n,seed)
    dec=m.decode(w,check=True)
    s=0
    for i,(expected,costs) in enumerate(reference(m,ty,min(64,n),seed)):
        assert [int.from_bytes(a.tobytes(),'little') for a in w[:,i]]==expected,(ty,i)
        assert q[:,i].tolist()==costs,(ty,i)
        s+=1
    v=m.info
    result=dict(arm=ty,n=n,scalar=s,failures=dec.sum(axis=0).tolist())
    if m.std:
        assert np.all(q==v['budget'])
        return result
    rules=v['policies'][ty]
    bits=np.unpackbits(w.view(np.uint8),axis=2,bitorder='little')
    tested=[]
    for name,r in rules['base']['regions'].items():
        i=int(name)
        def child(t):
            assert not bits[:,:,v['nodes'][t]['ids']].any()
            for a in v['nodes'][t]['ch']:child(a)
        for c in v['nodes'][i]['ch']:child(c)
        allcuts=r['rules']
        if ty=='paired':
            old=rules['original']['regions'].get(name)
            allcuts=[old['rules'][0] if old else None]+allcuts
        for b,cut in enumerate(allcuts):
            if cut is None:continue
            assert not bits[b,:,cut['force_zero']].any()
            assert np.max(bits[b][:,cut['count']].sum(axis=1))<=cut['k']
        tested.append(i)
    result['roots']=len(tested)
    if ty=='paired' and v['d']>5:
        assert np.array_equal(w[0],w[1]) and np.array_equal(q[0],q[1])
    result['cost']=[]
    for i,c in enumerate(q):
        rule=rules['original'] if ty=='paired' and i==0 else rules['base']
        assert rule['peak']<=v['cap'] and rule['expected']<v['budget']
        assert c.min()>=v['T']*(3*v['d']*(v['d']-1)+1)
        se=float(c.std(ddof=1))/math.sqrt(n)
        z=float(c.mean()-rule['expected'])/max(se,1.e-9)
        if full:assert abs(z)<7,(ty,z)
        result['cost'].append([float(c.mean()),se,rule['expected'],z])
    return result
def test(full):
    records={}
    for r in read('targets.json'):
        k,ty=r['key'],r['ty']
        for a in (['std','paired'] if ty=='paired' else [ty]):
            if k+'/'+a in records:continue
            m=get(k,a=='std')
            seed=int.from_bytes(hashlib.sha256(('H-validation/v1/'+k+'/'+a+'/'+str(full)).encode()).digest()[:8],'big')
            records[k+'/'+a]=verify(m,a,25000 if full else 257,seed,full)
            print(k,a,'ok',flush=True)
    assert len(records)==22
    print('PASS',len(records),'streams',sum(x['scalar'] for x in records.values()),'scalar draws')
    return records
if __name__=='__main__':
    assert sys.argv[1:] in [['--validate'],['--smoke']]
    full=sys.argv[1]=='--validate'
    records=test(full)
    Path('validation.json' if full else 'smoke.json').write_text(json.dumps(records,indent=1))
