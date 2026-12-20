"""Compiled implementation of sample.build for the frozen zero-only subtrees."""
import ctypes as ct
from pathlib import Path
import numpy as np
import sample
from budget import descendants

lib=ct.CDLL(str(Path(__file__).with_name('native.so')))
draw=lib.drawtree
ptr=ct.c_void_p
i64=ct.c_int64
draw.argtypes=[ptr,i64,ct.c_double,ptr,i64,i64,ptr,ptr,i64]
draw.restype=ct.c_int
getptr=ct.pythonapi.PyCapsule_GetPointer
getptr.argtypes=[ct.py_object,ct.c_char_p]
getptr.restype=ptr

class Tables:
    """Keep compressed arrays for at most one immutable policy at a time."""
    def __init__(self,m):
        self.limit=(512 if m.d==9 and m.blocks==5 else 96)*2**20
        self.plan=None
        self.entries={}
        self.size=0

    def start(self,plan):
        if self.plan is not plan:
            self.entries.clear()
            self.plan=plan
            self.size=0
        return self.compress

    def compress(self,m,u,cuts):
        from paired import compress
        if u.i not in self.entries:
            entry=compress(m,u,cuts)
            # Bound retained array bytes. If the cache is full, process this region once.
            size=entry[0].nbytes+sum(v.tab.nbytes+v.ph.nbytes+8*len(entry[0])+56
                                    for v in descendants(entry[1]))
            if self.size+size>self.limit:return entry
            self.entries[u.i]=entry
            self.size+=size
        return self.entries[u.i]

def build(m,root,n,rng,policy):
    if not m.nw:return sample.build(m,root,n,rng,policy)
    assert __debug__ and 0<m.p<1 and n>0 and policy[root.i] in ([0,1.0],[99999,1.0])
    if not hasattr(root,'table'):
        rows=[]
        masks=[]
        def visit(u):
            assert u.tab.shape==(len(u.tab),16,m.nw) and u.ph.shape==(len(u.ph),m.nw)
            assert u.tab.flags.c_contiguous and u.ph.flags.c_contiguous and u.tab.dtype==u.ph.dtype==np.uint64
            assert not u.known or policy[u.i] in ([0,1.0],[99999,1.0])
            if u is not root:assert policy[u.i]==[0,1.0]
            mask=np.zeros(m.nw,dtype=np.uint64)
            for idx,value in u.words:mask[idx]=value
            masks.append((mask,u.tab,u.ph))  # Keep all pointer owners alive.
            row=[0,len(u.S),len(u.tab),len(u.ph),u.tab.ctypes.data,u.ph.ctypes.data,mask.ctypes.data]
            rows.append(row)
            for v in u.children:visit(v)
            row[0]=len(rows)
        visit(root)
        root.table=np.array(rows,dtype=np.int64),masks,m.nw
    tree,owners,width=root.table
    assert m.nw==width and len(tree)==len(owners)
    W=np.zeros((n,m.nw),np.uint64)
    Q=np.zeros(n,np.int64)
    with rng.bit_generator.lock:
        rc=draw(getptr(rng.bit_generator.capsule,b'BitGenerator'),m.nw,m.p,tree.ctypes.data,len(tree),n,W.ctypes.data,Q.ctypes.data,int(policy[root.i][0]==0))
    if rc:raise RuntimeError(f'Native sampler error {rc}')
    return W,Q

def enable(m,plans,check):
    """Exercise both paths with disjoint preflight randomness before production."""
    assert __debug__ and not hasattr(m,'native_tables')
    tables=Tables(m)
    if check:
        from paired import joint
        for i,(name,plan) in enumerate(plans.items()):
            for shots in (37,2048):
                plain=np.random.default_rng([601347,i,shots])
                test=np.random.default_rng([601347,i,shots])
                expected,cost=joint(m,[plan],shots,plain)
                m.native_tables=tables
                actual,paid=joint(m,[plan],shots,test)
                del m.native_tables
                assert np.array_equal(actual,expected) and np.array_equal(paid,cost),name
                assert plain.bit_generator.state==test.bit_generator.state,name
        print('Native sampler matches baseline',m.job.name,list(plans),flush=True)
    m.native_tables=tables
