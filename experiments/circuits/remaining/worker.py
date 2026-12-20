"""One worker per frozen configuration. Retain each completed batch atomically."""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import gc, sys, time, json, hashlib
from pathlib import Path
import numpy as np
from fastcheck import wirecheck
from probe import check_readout
from ensemble import generate, digest
from circuit import ghz, Job
from common import seedof, meta
from controller import store
from model import Model
from outputs import make, pack
from policy import prepare, aware, verify
from cross import fixed, ps_sample
from joint_trial import sim
from sample import fill
from layout import reference

HERE = Path(__file__).resolve().parent


def circuit(s,key):
    if s["study"]=="inject":
        return Job("inject",2,9,{4:[(0,1)]},"??","?X",
                   [("flag","ZX","IX"),("branchX","XZ","XI"),("branchY","YZ","YI")],"01","01")
    if s["study"]=="teleport":
        return Job("teleport",2,9,{4:[(0,1)]},"?X","X?",
                   [("X","XI","XZ"),("Z","ZX","IX")],"01","01")
    if s["study"]=="ghz":
        base,desc = ghz(),None
    else:
        base,desc = generate(s["w"],s["L"],s["index"],key)
        assert digest(desc)==s["digest"]
    if s["mode"]=="joint":
        job = make(base,desc)
        assert len(job.H)==s["rank"] and (not desc or job.final==s["basis"])
        return job
    return base


def conditional(study, errors, seed):
    # Ideal inverse-input adaptive injection and ideal corrected teleportation.
    # Bit 0 is the flag (injection) or the phase (teleportation).
    coin = np.random.default_rng(seed).integers(2,size=len(errors),dtype=np.uint8).astype(bool)
    if study=="inject":
        f,x,y = errors.T
        return np.where(f, coin, np.where(coin,y,x))
    assert study=="teleport"
    phase,bit = errors.T
    return np.where(bit,coin,phase)


def fit(s,m,cap,budget):
    setup = prepare(m,cap)
    plans = {"B":setup[0]}
    if s["mode"]=="joint":
        plans["union"] = aware(m,setup,None)
        if s["rank"]>1:
            plans["single"] = aware(m,setup,0)
        if s["study"]=="ghz":
            plans["single23"] = aware(m,setup,1)
    elif s["study"]=="ghz":
        for i,t in enumerate(("XXX","ZZI","IZZ")):
            plans[t] = aware(m,setup,i)
            match = plans["fixed_"+t] = fixed(m,setup,i)
            assert match["peak"]==plans["B"]["peak"] and match["order"]==plans["B"]["order"]
    else:
        plans["C"] = aware(m,setup,0 if s["study"]=="random" else None)
    assert set(plans)==set(s["shots"])-{"A"}
    for plan in plans.values():
        verify(m,plan)
        assert plan["cap"]==cap and plan["budget"]==budget
        assert abs(sum(plan["segment_cost"])-sum(plans["B"]["segment_cost"])) < 1e-5
    return plans


def draw(s,m,dem,arm,plan,n,key,first):
    if s["mode"]=="joint":
        r = sim(m,arm,plan,n,key,s["rate"])
        return {k:r[k] for k in ("outputs","failure_masks","paid","paid2")}
    rng = np.random.default_rng(key)
    if arm=="A":
        q = np.full(n,len(m.Q),np.int64)
        if dem is not None:
            det,obs,_ = dem.compile_sampler(seed=key).sample(shots=n)
            errors = m.dec[0].decode_batch(det,enable_correlations=True)!=obs
        else:
            w = np.zeros((n,m.nw),np.uint64)
            for node in (m.root,m.tail):
                fill(rng,node,w,m.p)
            errors = m.decode(w)
    else:
        w,q = ps_sample(m,plan,n,rng,first)
        errors = m.decode(w)
    assert errors.shape==(n,len(m.job.tests))
    r = dict(failure_masks=np.bincount(pack(errors),minlength=2**len(m.job.tests)).tolist(),
             paid=int(q.sum()),paid2=int(q@q))
    if s["mode"]=="transfer":
        r["ideal_seed"] = seedof(key,m.job,s["rate"],"ideal")
        r["fail"] = int(conditional(s["study"],errors,r["ideal_seed"]).sum())
    return r


def simple(obj):
    return json.loads(json.dumps(obj,default=lambda x:x.item()))


def run(s,key,noise,n,dest,signature,*,check_native=False):
    if not __debug__:
        raise RuntimeError("Assertions required")
    start = time.monotonic()
    job = circuit(s,key)
    directory = dest/s["id"]
    directory.mkdir(exist_ok=True,parents=True)
    stamp = digest([signature,s,key,noise,n])
    marker = directory/"complete.json"
    if marker.exists():
        assert json.loads(marker.read_text())["stamp"]==stamp
        return
    def preserve(name,record):
        path = directory/name
        record = simple(record)
        if path.exists():
            assert json.loads(path.read_text())==record, path
        else:
            store(path,record)
    config = dict(stamp=stamp, spec=s, tests=job.tests, signs=job.signs, basis=job.final)
    if s["mode"]=="joint":
        config.update(H=job.H.tolist(),ideal=job.ideal.tolist(), labels=job.labels)
    preserve("job.json",config)
    for standard in (True,False):
        label = "A" if standard else "PS"
        m = Model(job,s["d"]+2*standard,s["rate"]/1000,standard)
        wirecheck(m)
        if s["mode"]=="joint":
            check_readout(m)
        dem = None
        if standard:
            cap,budget = reference(m), len(m.Q)
            plans = {"A":dict(peak=cap,segment_cost=[budget])}
            if s["mode"]!="joint":
                if s["study"]=="random":
                    dem = m.circs[0].detector_error_model()
                else:
                    m.faults(True)
        else:
            plans = fit(s,m,cap,budget)
            from fast import enable
            enable(m,plans,check_native)
        preserve(label+".json",dict(meta=meta(m),cap=cap,budget=budget,stamp=stamp,
             plans={a:{k:v for k,v in pl.items() if k in
                    ("peak","active","order","segment_cost","cuts","details","ids")}
                    for a,pl in plans.items()}))
        for arm,plan in plans.items():
            expected = sum(plan["segment_cost"])
            assert expected<=budget+1.e-6 and plan["peak"]<=cap
            assert s["shots"][arm]==(s["hi"][arm]-s["lo"][arm])*n
            for b in range(s["lo"][arm],s["hi"][arm]):
                path = directory/f"{arm}_{b:06}.json"
                seed = seedof(noise,job,s["rate"],(s["key"],arm,b))
                if path.exists():
                    row = json.loads(path.read_text())
                    assert (row["stamp"],row["seed"],row["n"])==(stamp,seed,n)
                else:
                    row = draw(s,m,dem,arm,plan,n,seed,b==s["lo"][arm])
                    row.update(stamp=stamp,seed=seed,n=n)
                    row["hash"] = digest(row)
                    store(path,row)
                assert row["hash"]==digest({k:v for k,v in row.items() if k!="hash"})
                assert sum(row["failure_masks"])==n and sum(row.get("outputs",[n]))==n
                se = (max(0,n*row["paid2"]-row["paid"]**2)/(n*n*(n-1)))**.5
                assert abs(row["paid"]/n-expected)<=8*se+1.e-6
        del m,dem,plans,plan
        gc.collect()
    store(marker,dict(stamp=stamp,seconds=time.monotonic()-start,shots=s["shots"]))
