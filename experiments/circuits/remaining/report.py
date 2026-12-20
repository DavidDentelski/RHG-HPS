"""Verify every frozen task and report fixed and circuit-paired pointwise intervals."""
from pathlib import Path
import csv, json, hashlib, math, sys
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import beta,t
from common import seedof
from types import SimpleNamespace
from ensemble import digest

HERE = Path(__file__).resolve().parent


def contrast(a,b):
    x,y = np.array([x/n for x,n in a]),np.array([x/n for x,n in b])
    if y.mean()==0:
        return (None,None,None)
    ratio = x.mean()/y.mean()
    mid = 100*(1-ratio)
    if len(x)>1:
        if x.mean()==0:
            return mid,None,None
        half = t.ppf(.975,len(x)-1)*np.std(x/x.mean()-y/y.mean(),ddof=1)/len(x)**.5
    else:
        (f,n),(g,m) = a[0],b[0]
        if not f or f==n or g==m:
            def exact(k,z):
                return (0 if k==0 else beta.ppf(.0125,k,z-k+1),
                        1 if k==z else beta.ppf(.9875,k+1,z-k))
            lo,hi = exact(f,n)
            q,r = exact(g,m)
            return mid,100*(1-hi/q) if q else None,100*(1-lo/r)
        half = 1.959964*math.sqrt(max(0,1/f+1/g-1/n-1/m))
    return mid,100*(1-ratio*np.exp(half)),100*(1-ratio*np.exp(-half))


def report(dest,plan,sig,*,interim=False):
    read = lambda f:json.loads(f.read_text())
    totals,configs,counts = defaultdict(Counter),{},defaultdict(Counter)
    seen = set()
    for s in plan["jobs"]:
        dr = dest/s["id"]
        stamp = digest([sig,s,plan["circuit_key"],plan["master"],plan["unit"]])
        marker = read(dr/"complete.json")
        cfg = read(dr/"job.json")
        assert cfg["stamp"]==marker["stamp"]==stamp and marker["shots"]==s["shots"]
        name = dict(ghz="ghz",inject="inject",teleport="teleport").get(
            s["study"],f"rand_w{s['w']}_L{s['L']:02}_{s['index']:03}")
        info = {tag:read(dr/(tag+".json")) for tag in ["A","PS"]}
        for rec in info.values():
            assert rec["stamp"]==stamp
            assert rec["budget"]==info["A"]["budget"] and rec["cap"]==info["A"]["cap"]
        key = s["key"]
        token = digest([{k:v for k,v in r.items() if k not in ("stamp","spec")}
                        for r in [cfg,*info.values()]])
        assert configs.setdefault(key,(token,cfg,info))[0]==token
        for arm,n in s["shots"].items():
            out = totals[key,arm]
            before = out["n"]
            for b in range(s["lo"][arm],s["hi"][arm]):
                row = read(dr/f"{arm}_{b:06}.json")
                h = row.pop("hash")
                assert digest(row)==h and row["stamp"]==stamp
                seed = seedof(plan["master"],SimpleNamespace(name=name),s["rate"],(key,arm,b))
                assert seed==row["seed"] and seed not in seen
                seen.add(seed)
                assert row["n"]==plan["unit"] and sum(row["failure_masks"])==row["n"]
                out.update({k:row[k] for k in ("paid","paid2","n")})
                if s["mode"]=="joint":
                    assert sum(row["outputs"])==row["n"]
                    bad = sum(x for x,y in zip(row["outputs"],cfg["ideal"]) if not y)
                    assert bad==row["n"]-row["failure_masks"][0]
                    counts[key,arm]["outside_support"] += bad
                elif s["mode"]=="transfer":
                    assert seedof(seed,SimpleNamespace(name=name),s["rate"],"ideal")==row["ideal_seed"]
                    counts[key,arm]["corrected_error"] += row["fail"]
                else:
                    for j,(label,_,_) in enumerate(cfg["tests"]):
                        counts[key,arm][label]+=sum(v for i,v in enumerate(row["failure_masks"]) if i>>j & 1)
            assert out["n"]-before==n
    assert sum(r["n"] for r in totals.values())==plan["totals"]["draws"]
    costs,raw,summary = [],[],[]
    grouped = defaultdict(lambda:defaultdict(dict))
    for (key,arm),values in totals.items():
        _,cfg,info = configs[key]
        s = cfg["spec"]
        rec = info["A" if arm=="A" else "PS"]
        pl = rec["plans"][arm]
        n,v,v2 = [values[k] for k in ("n","paid","paid2")]
        se = math.sqrt(max(0,n*v2-v*v)/(n*n*(n-1)))
        assert pl["peak"]<=rec["cap"] and sum(pl["segment_cost"])<=rec["budget"]+1.e-6
        costs.append(dict(key=key,arm=arm,n=n,expected=sum(pl["segment_cost"]),observed=v/n,
                          se=se,budget=rec["budget"],peak=pl["peak"],cap=rec["cap"],
                          observed_ok=v/n+1.96*se<=rec["budget"]+1.e-6))
        for test,f in counts[key,arm].items():
            raw.append(dict(key=key,arm=arm,endpoint=test,failures=f,n=n,rate=f/n))
            group = (s["study"],s["mode"],s["w"],s["L"],s["d"],s["rate"],test)
            grouped[group][arm][key]=(f,n)
            if s["mode"]=="joint" and s["rank"]==1 and arm=="union":
                grouped[group]["single"][key]=(f,n)
    for group,arms in grouped.items():
        keys = sorted(arms["A"])
        assert len(keys)==(plan["reps"] if group[0]=="random" else 1)
        assert all(sorted(values)==keys for values in arms.values())
        for arm in arms:
            for ref in ("A","B","single","single23"):
                if ref not in arms or arm==ref or arm=="A" or (arm=="B" and ref!="A"):
                    continue
                if ref.startswith("single") and arm!="union":
                    continue
                mid,lo,hi = contrast(*[[arms[x][k] for k in keys] for x in (arm,ref)])
                summary.append(dict(zip(("study","mode","width","layers","d","p_per_mille","endpoint"),group),
                       arm=arm,reference=ref,circuits=len(keys),reduction_pct=mid,lo95=lo,hi95=hi,
                       within_5pp=lo is not None and hi is not None and max(mid-lo,hi-mid)<=5))
    if interim:return costs,raw,summary
    for name,rows in (("resources",costs),("counts",raw),("contrasts",summary)):
        with (dest.parent/(name+".csv")).open("w",newline="") as file:
            wr=csv.DictWriter(file,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    print(len(seen),"verified batches",sum(not x["observed_ok"] for x in costs),"observed cost flags")
