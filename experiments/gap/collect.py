"""Read only the exact batch list. Return an auditable set of sufficient statistics and estimates."""
from campaign import PLAN,META,POLICIES,token,signature,verify_plan
from estimates import paired,segment,contrast,holm
from collections import defaultdict
import numpy as np
import json, math
from pathlib import Path

def collect(dest,tasks,local):
    dest=Path(dest)
    verify_plan(tasks,local)
    assert {p.stem for p in dest.glob('*.npz')}=={token(t) for t in tasks}
    grouped=defaultdict(list)
    for task in tasks:grouped[task[0]].append(task)
    assert set(grouped)==set(PLAN)
    details={}
    rows=[]
    for name,jobs in grouped.items():
        m=PLAN[name]
        meta=META[name]
        h=np.zeros(256,np.int64)
        q=np.zeros(4,np.int64)
        q2=q.copy()
        n=0
        b=[];y=[];f=[]
        for job in jobs:
            _,kind,i,size,_=job
            with np.load(dest/(token(job)+'.npz'),allow_pickle=False) as a:
                assert str(a['key'])==signature(job) and a['n']==size
                if kind=='h':
                    assert a['hist'].sum()==size and a['hist'].min()>=0
                    h+=a['hist'];q+=a['q'];q2+=a['q2']
                elif kind=='p':
                    n+=size
                    assert len(a['F'])<=size
                    f.append(a['F']);y.append(a['scores'])
                else:
                    assert len(a['refs'])==63*size
                    b.append(a['refs'])
        nh=int(h.sum())
        assert nh==(192 if local else m['nh'])
        assert n==((192 if m['ns'] else 0) if local else m['ns'])
        mu,v,fx,fz,both,diff=paired(h)
        avg=q/nh
        se=np.sqrt(np.maximum(q2/nh-avg**2,0)/(nh-1))
        upper=avg+1.95996398454*se
        row=dict(nh=nh,ns=n,mean=mu.tolist(),fx=fx.tolist(),fz=fz.tolist(),both=both.tolist(),
                 different=diff.tolist(),cov=v.tolist(),expected=meta['expected'],charge=avg.tolist(),
                 upper95=upper.tolist(),budget=m['budget'],peak=m['peak'],cap=m['cap'],
                 resources_pass=bool(m['peak']<=m['cap'] and max(upper)<=m['budget']))
        details[name]=row
        for j in [2,3]:
            rows.append(dict(case=name,test='gap_vs_count',score=POLICIES[j],
                        **contrast(mu[j],mu[0],v[j,j],v[0,0],v[j,0],meta['equivalent'][j])))
        if n:
            refs=np.vstack(b)
            assert len(refs)==63*(2 if local else m['groups'])
            sm,sv,sx,sz,sb=segment(n,np.vstack(f),np.vstack(y),refs,meta['alpha'])
            row.update(groups=len(refs)//63,alpha=meta['alpha'],parts=meta['parts'],
                       segment_peak=m['segment_peak'],seg_mean=sm.tolist(),seg_cov=sv.tolist(),
                       raw_failures=sum(map(len,f)),weighted_fx=sx.tolist(),weighted_fz=sz.tolist(),
                       weighted_both=sb.tolist())
            for j in [2,3]:
                rows.append(dict(case=name,test='hierarchy_vs_segment',score=POLICIES[j],
                                 **contrast(mu[0],sm[j],v[0,0],sv[j,j])))
    assert len(rows)==234
    holm(rows)
    report=dict(mode='test' if local else 'confirmation',cases=details,contrasts=rows)
    (dest/'report.json').write_text(json.dumps(report,allow_nan=False,indent=1))
    return report

