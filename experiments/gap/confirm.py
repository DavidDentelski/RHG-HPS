"""One fixed-size job. No data from the local tests or initial audit are read."""
from campaign import *
from collect import collect
master=Path('production_seed.txt').read_text().strip()
assert len(master)==64 and sys.flags.optimize==0
schedule=list(jobs(master,False))
seeds=set(verify_plan(schedule,False))
assert len(seeds)==44711 and len(schedule)==44343
assert all(a['expected']<=PLAN[k]['budget'] and a['peak']<=PLAN[k]['cap'] for k,a in META.items())
assert [(k,v['changed']) for k,v in META.items() if v['changed']]==[('5_11_4',['31','45','46'])]
assert np.allclose(META['5_11_4']['parts'],[945.0639909041463,442.1570090958537],rtol=0,atol=1e-6)
assert sum(bool(v['ns']) for v in PLAN.values())==45
print('Verified',len(schedule),'batches',len(seeds),'seeds')
def smoke():
    for name in ['5_11_4','9_7_5','9_11_5']:
        h,p=samples(name)
        s=seed('runtime-test-only',name,'h',0)
        assert s not in seeds
        w,q=h.draw(160,s)
        f=h.decode(w,verify=True)
        assert histogram(f,q)['hist'].sum()==160
        if PLAN[name]['ns']:
            for kind in ('p','r'):
                ids=tuple(seed('runtime-test-only',name,kind,0,j) for j in range(len(META[name]['alpha']) if kind=='r' else 1))
                assert not set(ids)&seeds
                res=compute((name,kind,0,64 if kind=='p' else 1,ids))
                assert all(np.isfinite(a).all() for a in res.values())
        print('Passed package smoke',name)
if __name__=='__main__':
    if sys.argv[1:]==['--smoke']:smoke()
    elif sys.argv[1:]==['--confirm']:
        workers=min(192,len(os.sched_getaffinity(0)))
        t=time.monotonic()
        print('Starting preloading and production')
        completed=run('results',master,workers,False)
        assert completed==schedule
        print('Sampling complete',time.monotonic()-t)
        # The report will also be rebuilt locally from the raw files.
        report=collect(Path('results'),completed,False)
        print('Validated',len(report['contrasts']),'contrasts in',round(time.monotonic()-t,2),'s')
    else:raise SystemExit('choose an explicit mode')
