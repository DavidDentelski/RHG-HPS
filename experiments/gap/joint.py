import ctypes as ct
import numpy as np
from pathlib import Path
from model import Model

I, U, P, D = ct.c_int, ct.c_uint64, ct.c_void_p, ct.c_double


class Node(ct.Structure):
    _fields_ = [
        ("cz", P),
        ("ph", P),
        ("count", P),
        ("ng", I),
        ("nz", I),
        ("cost", I),
        ("nch", I),
        ("ch", I * 16),
    ]


class Cut(ct.Structure):
    _fields_ = [("probs", P), ("off", I), ("bits", I)]


lib = ct.CDLL(str(Path("backend.so").resolve()))
lib.sample.argtypes = [P, P, I, I, I, D, U, I, P, P]
lib.sample.restype = I


class Sample:
    def __init__(self, m, arms):
        self.m = m
        self.nl = len(arms)
        self.arrs = []

        def addr(v):
            assert v.flags.c_contiguous
            self.arrs.append(v)
            return v.ctypes.data

        nodes = []
        cuts = []
        for i, u in enumerate(m.nodes + [m.tail]):
            ch = [v.i for v in u.children]
            assert len(ch) <= 16 and (u == m.tail or u.i == i)
            active = i in arms[0]
            assert all((i in a) == active for a in arms)
            nodes.append(
                Node(
                    addr(u.tab),
                    addr(u.ph),
                    1 if active else None,
                    len(u.tab),
                    len(u.ph),
                    0 if ch else len(u.S),
                    len(ch),
                    (I * 16)(*ch),
                )
            )
            for a in arms:
                if active:
                    arr = np.ascontiguousarray(a[i], dtype=np.float64)
                    assert (
                        arr[0] == 1 and np.all((arr >= 0) & (arr <= 1)) and len(arr) == 1 << len(u.ids)
                    )
                    assert u.ids == list(range(u.ids[0], u.ids[0] + len(u.ids))) and len(u.ids) < 31
                    cuts.append(Cut(addr(arr), u.ids[0], len(u.ids)))
                else:
                    cuts.append(Cut(None, 0, 0))
        self.nodes = (Node * len(nodes))(*nodes)
        self.cuts = (Cut * len(cuts))(*cuts)

    def draw(self, n, seed):
        m = self.m
        w = np.zeros((self.nl, n, m.nw), np.uint64)
        q = np.zeros(w.shape[:2], np.int32)
        assert not lib.sample(
            self.nodes,
            self.cuts,
            len(m.nodes) - 1,
            m.nw,
            self.nl,
            m.p,
            seed,
            n,
            w.ctypes.data,
            q.ctypes.data,
        )
        assert q.min() >= len(m.Q)
        return w, q

    def decode(self, W, verify=False):
        F = np.zeros((self.nl, len(W[0]), 2), np.uint8)
        for l, w in enumerate(W):
            if not l:
                F[l] = self.m.decode(w)
            else:
                diff = (w != W[0]).any(1)
                F[l] = F[0]
                if diff.any():
                    F[l, diff] = self.m.decode(w[diff])
                if verify:
                    assert np.array_equal(F[l, :500], self.m.decode(w[:500]))
        return F
