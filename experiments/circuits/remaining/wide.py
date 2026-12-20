"""Exact Fourier marginal for the initial d=9 slot, including its last 26 checks.

Use the same physical factors as budget.py. Contract consecutive elimination
steps by grouping factors on opposite sides of a separator into two matrices.
No low-rank approximation, dropping checks, or clipping at a smaller stage.
"""
import itertools,json,time,math,sys
from pathlib import Path
import numpy as np
from budget import multiply,factors

HERE=Path(__file__).resolve().parent
ORDER=json.loads((HERE/'order.json').read_text())
PINS=(201,202,205,206)
# Each group covers a consecutive sequence of eliminations whose scopes
# decrease by one bit per step. All other steps use ordinary averaging.
GROUPS={106:108,108:112,113:121,121:127,127:137,137:142,146:152,
        152:154,154:163,164:166,166:171,173:178,178:190}

def combine(fs,elim):
    """Average a product over the Fourier indices in elim by batched GEMM."""
    fs=sorted(fs,key=lambda v:-len(v[0]))
    left,right=[fs[0]],[fs[1]]
    a,b=set(left[0][0])|elim,set(right[0][0])|elim
    for axes,u in fs[2:]:
        s=set(axes)
        if (len(s-a),len(a)) <= (len(s-b),len(b)):
            a.update(s)
            left.append((axes,u))
        else:
            b.update(s)
            right.append((axes,u))
    shared=sorted((a&b)-elim)
    x,y,k=sorted(a-b),sorted(b-a),sorted(elim)
    assert max(len(a),len(b),len(shared+x+y))<=26
    def matrix(group,axes,n,m):
        idx,val=multiply(group,elim)
        assert set(idx)==set(axes)
        return val.transpose([idx.index(i) for i in axes]).reshape(-1,1<<n,1<<m)
    lhs=matrix(left,shared+x+k,len(x),len(k))
    rhs=matrix(right,shared+k+y,len(k),len(y))
    out=lhs@rhs
    out*=2.**-len(k)
    dims=shared+x+y
    order=tuple(sorted(dims))
    return order,out.reshape((2,)*len(dims)).transpose([dims.index(i) for i in order])

def reduce_network(fs,order,groups,start,end):
    j=start
    while j<end:
        nxt=groups.get(j,j+1)
        elim=set(order[j:nxt])
        use,keep=[],[]
        for row in fs:
            (keep if elim.isdisjoint(row[0]) else use).append(row)
        fs=keep
        if nxt==j+1:
            q=order[j]
            assert len(set().union(*(a for a,v in use)))<=26
            a,v=multiply(use,[q])
            fs.append((tuple(i for i in a if i!=q),v.mean(axis=a.index(q))))
            del v
        else:
            fs.append(combine(use,elim))
        del use,row
        j=nxt
    return fs

def inverse(z,n):
    for i in range(n):
        r=np.moveaxis(z,i,0)
        a,b=r[0].copy(),r[1].copy()
        r[0]=(a+b)*.5
        r[1]=(a-b)*.5

def slice_row(prefix,order,groups,j,new,pins,bits):
    fixed=dict(zip(pins,bits,strict=True))
    fs=[]
    for a,v in prefix:
        sub=tuple(i for i in a if i not in fixed)
        fs.append((sub,v[tuple(fixed.get(i,slice(None)) for i in a)]))
    a,z=multiply(reduce_network(fs,order,groups,j,len(order)),set(new)-set(pins))
    assert set(a)==set(new)-set(pins)
    ends=(float(z.flat[0]),float(z.flat[-1]))
    inverse(z,len(a))
    wt=np.bitwise_count(np.arange(z.size,dtype=np.uint32))
    return np.bincount(wt,weights=z.ravel(),minlength=len(a)+1),ends

def finish(rows,n,oldmass):
    z=np.stack([v for v,_ in rows])
    z=z.reshape((2,)*n+(z.shape[-1],))
    inverse(z,n)
    raw=np.zeros(n+z.shape[-1])
    # Binning the free syndrome bits commutes with the remaining Walsh axes.
    for index,value in enumerate(z.reshape(1<<n,-1)):
        k=index.bit_count()
        raw[k:k+len(value)]+=value
    assert z.min()>-1e-12 and raw.min()>-1e-12 and np.isfinite(raw).all()
    assert abs(raw.sum()/oldmass-1)<2e-10
    assert abs(raw.sum()-rows[0][1][0])<1e-11
    assert abs(raw@((-1.)**np.arange(len(raw)))-rows[-1][1][1])<1e-11
    return raw.clip(min=0)

def reference(d=9,p=.003):
    from model import Model
    from circuit import Job
    m=Model(Job("id",1,9,{},"X","X",[("X","X","X")]),d,p)
    return m,m.root.children[0]

def compute(out,p=.003,limit=None,only=None):
    from offline import saved,identify,row_key
    m,u=reference(p=p)
    assert sorted(u.ids)==list(range(190,216))
    assert sorted(ORDER)==list(range(190))
    mass=math.prod(saved(m,c)[0] for c in u.children)
    started=time.perf_counter()
    prefix=reduce_network(factors(u,p),ORDER,GROUPS,0,98)
    data=Path(out)
    data.mkdir(parents=True,exist_ok=True)
    key=f"{m.d}/{m.p}/{identify(m)[0,0]}"
    if only is None:print(key, 'prior',mass,flush=True)
    rows=[]
    for i,bits in enumerate(itertools.product(range(2),repeat=len(PINS))):
        if only is not None and only!=i:continue
        if limit and i>=limit:return
        f=data/f"p{int(1000*p)}_{i}.json"
        if f.exists():
            rec=json.loads(f.read_text())
            assert rec['key']==key and tuple(rec['bits'])==bits
            row=(np.array(rec['v']),rec['ends'])
        else:
            row=slice_row(prefix,ORDER,GROUPS,98,u.ids,PINS,bits)
            tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(key=key,bits=bits,v=row[0].tolist(),ends=row[1])))
            tmp.replace(f)
        if only is not None:return
        rows.append(row)
        if i<2 or (i+1)%8==0:print(i+1,'slices',round(time.perf_counter()-started,2),'s')
    raw=finish(rows,len(PINS),mass)
    print('raw',raw,'p0',raw[0]/mass)
    final=data/f"solved_{int(1000*p)}.json"
    final.write_text(json.dumps({key:{row_key(u):raw.tolist()}}))
    return raw

if __name__=='__main__':
    compute(sys.argv[1],int(sys.argv[2])/1000,int(sys.argv[3]) if len(sys.argv)>3 else None)
