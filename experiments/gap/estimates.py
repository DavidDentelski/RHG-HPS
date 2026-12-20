"""Paired X/Z and policy covariance; independent proposal and reference panels."""
import math
import numpy as np

def paired(hist):
    f=((np.arange(256)[:,None]>>np.arange(8))&1).reshape(256,4,2)
    n=hist.sum()
    z=f.mean(axis=2)
    means=hist@z/n
    var=((z.T*hist)@z/n-np.outer(means,means))/(n-1)
    return means,var,hist@f[:,:,0],hist@f[:,:,1],hist@f.prod(2),hist@(z!=z[:,:1])

def segment(n,flags,scores,refs,alpha):
    # Integrate randomized ranks over independent panels of 63 synthetic draws.
    m=len(alpha)
    assert n>=len(flags) and n>1 and flags.shape==(len(scores),2)
    assert np.all((flags==0)|(flags==1)) and flags.any(1).all()
    assert scores.shape==(len(flags),m,4) and refs.shape[1:]==(m,4)
    assert len(refs)%63==0 and np.isfinite(scores).all() and np.isfinite(refs).all()
    groups=refs.reshape(-1,63,m,4)
    assert len(groups)>1
    a=np.zeros((len(scores),4))
    panel=[]
    meanF=flags.mean(1)
    for block in groups:
        w=np.ones_like(a)
        for j,p in enumerate(alpha):
            assert 0<p<=1
            for c in range(4):
                r=np.sort(block[:,j,c])
                x=scores[:,j,c]
                lo=r.searchsorted(x)
                hi=r.searchsorted(x,side='right')
                w[:,c]*=np.clip((64*p-lo)/(1+hi-lo),0,1)
        a+=w
        panel.append(meanF@w/(n*np.prod(alpha)))
    a/=len(groups)
    vals=a*meanF[:,None]/np.prod(alpha)
    means=vals.sum(0)/n
    assert np.allclose(np.mean(panel,axis=0),means,atol=1e-13,rtol=1e-10)
    var=(vals.T@vals/n-np.outer(means,means))/(n-1)
    # Conservative treatment of the small proposal-by-group interaction.
    var+=np.cov(np.asarray(panel).T,ddof=1)/len(groups)
    return means,var,a.T@flags[:,0],a.T@flags[:,1],a.T@flags.prod(1)

def contrast(x,y,vx,vy,cov=0,equal=False):
    if equal:
        assert abs(x-y)<1e-12
        return dict(reduction=0.,lo=0.,hi=0.,p=1.,status='identical',within5=True)
    ratio=x/y if y>0 else None
    result=dict(reduction=None if ratio is None else 100*(1-ratio),lo=None,hi=None,
                p=None,status='insufficient',within5=False)
    if min(x,y)<=0:return result
    se=math.sqrt(max(0,vx/(x*x)+vy/(y*y)-2*cov/(x*y)))
    if se<=1e-10:return result
    lo,hi=[100*(1-ratio*math.exp(c*se)) for c in [1.95996398454,-1.95996398454]]
    margin=max(result['reduction']-lo,hi-result['reduction'])
    result.update(lo=lo,hi=hi,p=math.erfc(abs(math.log(ratio)/se)/math.sqrt(2)),
                  status='positive' if lo>0 else 'negative' if hi<0 else 'unresolved',
                  within5=bool(margin<=5),margin_pp=margin)
    return result

def holm(rows):
    for family in {r['test'] for r in rows}:
        def get(r):return r['p'] if r['p'] is not None else 1.
        subset=sorted([r for r in rows if r['test']==family],key=get)
        last=0.
        for i,r in enumerate(subset):
            last=max(last,min(1.,(len(subset)-i)*get(r)))
            r['holm_p']=last if r['p'] is not None else None

