"""Exact unweighted cost tables, shared only by identical Fourier inputs."""
from pathlib import Path
import numpy as np
import hashlib,json
from functools import lru_cache

HERE=Path(__file__).resolve().parent
TABLE=HERE/"offline.json"

def signature(root,local=False):
    # All checks covered by this slot are consecutive in the global bitset.
    # Z and four single-Pauli responses uniquely determine every noise factor.
    n=len(root.known)
    start=root.known[0]
    assert root.known==list(range(start,start+n))
    byte,offset=divmod(0 if local else start,64)
    span=(offset+n+63)//64
    h=hashlib.sha256()
    def absorb(a):
        a=np.ascontiguousarray(a)
        arr=np.unpackbits(a.view(np.uint8),axis=-1,bitorder="little")[...,offset:offset+n]
        h.update(np.packbits(arr,axis=-1,bitorder="little").tobytes())
    def visit(v):
        h.update(str((v.stage,v.key,len(v.S),len(v.children),
                      tuple(i-start for i in v.ids),len(v.ph),len(v.tab))).encode())
        absorb(v.ph[:,byte:byte+span])
        absorb(v.tab[:,[1,2,4,8],byte:byte+span])
        for c in v.children:visit(c)
    visit(root)
    return h.hexdigest()

def identify(m):
    if not hasattr(m,"cost_signature"):
        m.cost_signature={(v.seg,v.block):signature(v) for v in m.root.children}
    return m.cost_signature

@lru_cache(None)
def records():
    if not TABLE.exists():return {}
    data=json.loads(TABLE.read_text())
    paths=[HERE/'solved_3.json']
    import os
    if "RHG_VERIFIED_TABLES" in os.environ:
        paths.extend(Path(os.environ['RHG_VERIFIED_TABLES'])/f"solved_{p}.json" for p in (4,5))
    for f in paths:
        if not f.is_file():continue
        for key,entries in json.loads(f.read_text()).items():
            assert not set(entries)&set(data[key])
            data[key].update(entries)
    return data

def row_key(u):
    return str((u.stage,u.key))

def saved(m,u):
    if not records():return None
    h=identify(m)[u.seg,u.block]
    key=f"{m.d}/{m.p}/{h}"
    group=records().get(key)
    if group is None: return None
    data=group.get(row_key(u))
    if data is None:return None
    assert len(data)==len(u.ids)+1
    return np.array(data,dtype=float)

def generate(dest):
    from model import Model
    from circuit import Job
    from common import save
    data={}
    for d in (5,7,9):
        m=Model(Job("id",1,9,{},"X","X",[("X","X","X")]),d,.003)
        sig=identify(m)
        for p in (3,4,5):
            cache=json.loads((Path(dest)/f"known_{d}_{p}.json").read_text())
            for root in m.root.children:
                name=f"{d}/{p/1000}/{sig[root.seg,0]}"
                desc={}
                for v in m.nodes[:-1]:
                    if v.seg!=root.seg:continue
                    rec=cache.get(str(v.i))
                    if rec is None:
                        assert d==9 and len(v.ids)==26
                        continue
                    den=np.prod([cache[str(c.i)]["p0"] for c in v.children])
                    raw=np.asarray(rec["dist"])*den
                    assert abs(raw[0]-rec["p0"])<1e-12 and abs(sum(raw)/den-1)<2e-10
                    assert row_key(v) not in desc
                    desc[row_key(v)]=raw.tolist()
                data[name]=desc
    save(TABLE,data)
    print(len(data),"offline tables",sum(map(len,data.values())),"cached nodes")

if __name__=="__main__":
    import sys
    generate(sys.argv[1])
