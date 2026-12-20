"""Deterministic sparse simulator. Circuit-dependent data come from prepare.py."""

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import ctypes as ct
import json, hashlib, time, sys
from functools import lru_cache
import stim, pymatching
import numpy as np

I = ct.c_int
D = ct.c_double
P = ct.c_void_p
U = ct.c_uint64


class Node(ct.Structure):
    _fields_ = [
        ("g", P),
        ("z", P),
        ("m", P),
        ("ng", I),
        ("nz", I),
        ("cost", I),
        ("nch", I),
        ("ch", I * 16),
    ]


class Cut(ct.Structure):
    _fields_ = [("count", P), ("force", P), ("f", D), ("k", I)]


lib = ct.CDLL(str(Path("draw.so").resolve()))
lib.draw.argtypes = [P, I, I, D, U, I, P, I, P, I, P, P, P]
lib.draw.restype = I
lib.select_bits.argtypes = [P, P, I, I, P, I, P, P, P]
lib.select_bits.restype = None
read = lambda f: json.loads(Path(f).read_text())
cfg = read("design.json")


class Sampler:
    def ptr(self, a):
        assert a.flags["C_CONTIGUOUS"]
        self.arrays.append(a)
        return a.ctypes.data

    def mask(self, ids):
        if not ids:
            return None
        assert len(ids) == len(set(ids)) and max(ids) < 64 * self.nw
        val = sum(1 << j for j in ids)
        return self.ptr(np.frombuffer(val.to_bytes(8 * self.nw, "little"), np.uint64))

    def __init__(self, key, std):
        info = self.info = read("frozen/" + key + ".json")
        self.std = std
        self.arrays = []
        self.r = info["r"] * 0.001
        self.np = len(info["products"])
        nodes = info["nodes"] if not std else [dict(ch=[], cost=info["budget"], ids=[])]
        self.nodes = (Node * (len(nodes) + 1))()
        with np.load(
            "cache/" + key + ("_A" if std else "_P") + ".npz", allow_pickle=False
        ) as z:
            self.ids = []
            self.decs = []
            for h in range(self.np):
                c = z["c" + str(h)].tobytes()
                assert hashlib.sha256(c).hexdigest() == info["hashes"][int(std)][h]
                dem = stim.Circuit(c.decode()).detector_error_model(
                    decompose_errors=True
                )
                self.decs.append(
                    pymatching.Matching.from_detector_error_model(
                        dem, enable_correlations=True
                    )
                )
                self.ids.append(np.ascontiguousarray(z["id" + str(h)], np.int32))
                assert len(self.ids[-1]) == dem.num_detectors + 1
            for i, u in enumerate(nodes + [dict(ch=[], cost=0, ids=[])]):
                f = "tail" if i == len(nodes) else str(i)
                g, p = z["g" + f], z["p" + f]
                self.nw = p.shape[1]
                assert len(u["ch"]) <= 16 and g.shape == (len(g), 16, self.nw)
                assert p.dtype == g.dtype == np.uint64 and self.nw <= 96
                self.nodes[i] = Node(
                    self.ptr(g),
                    self.ptr(p),
                    self.mask(u["ids"]),
                    len(g),
                    len(p),
                    u["cost"],
                    len(u["ch"]),
                    (I * 16)(*u["ch"]),
                )
        self.settings = {}
        if std:
            self.settings["std"] = (
                np.array([], np.int32),
                1,
                None,
                np.array([0, 1], np.int32),
            )
        else:
            for ty, q in info["policies"].items():
                ids = sorted(map(int, q["base"]["regions"]))
                nr = len(ids)
                streams = 2 + self.np
                rules = []
                covered = set()
                for ri in ids:
                    children = nodes[ri]["ch"]

                    def visit(i):
                        assert i not in covered
                        covered.add(i)
                        for v in nodes[i]["ch"]:
                            visit(v)

                    visit(ri)
                    base = q["base"]["regions"][str(ri)]
                    prior = q["original"]["regions"].get(str(ri))
                    if prior is None:
                        assert q["different"] and set(children) <= set(
                            map(int, q["original"]["regions"])
                        )
                        assert all(
                            q["original"]["regions"][str(t)]["rules"][0]["k"] == 0
                            for t in children
                        )
                        old = None
                    else:
                        old = prior["rules"][0]
                    for r in [old] + base["rules"]:
                        if r is None:
                            rules.append(Cut(None, None, 1.0, -1))
                        else:
                            assert r["k"] >= 1 or r["f"] == 1
                            assert 0 <= r["f"] <= 1 and (
                                set(r["count"]) | set(r["force_zero"])
                            ) <= set(nodes[ri]["ids"])
                            rules.append(
                                Cut(
                                    self.mask(r["count"]),
                                    self.mask(r["force_zero"]),
                                    r["f"],
                                    r["k"],
                                )
                            )
                assert (
                    sum(nodes[i]["cost"] for i in covered)
                    == info["blocks"]
                    * info["T"]
                    * (3 * info["d"] * (info["d"] - 1) + 1)
                    if "blocks" in info
                    else sum(nodes[i]["cost"] for i in covered)
                    == (1 + (info["g"] == "CX"))
                    * info["T"]
                    * (3 * info["d"] * (info["d"] - 1) + 1)
                )
                assert len(rules) == nr * streams
                remain = np.array(
                    [i for i in range(len(nodes) + 1) if i not in covered], np.int32
                )
                self.settings[ty] = (
                    np.array(ids, np.int32),
                    streams,
                    (Cut * len(rules))(*rules),
                    remain,
                )

    def sample(self, ty, n, seed):
        roots, count, cuts, tail = self.settings[ty]
        W = np.zeros((count, n, self.nw), np.uint64)
        Q = np.zeros((count, n), np.int32)
        err = lib.draw(
            self.nodes,
            self.nw,
            n,
            self.r,
            seed,
            len(roots),
            roots.ctypes.data,
            count,
            cuts,
            len(tail),
            tail.ctypes.data,
            W.ctypes.data,
            Q.ctypes.data,
        )
        if err:
            raise RuntimeError(err)
        if self.std:
            Q[:] = self.info["budget"]
        return W, Q

    def decode(self, W, check=False):
        n = W.shape[1]
        result = np.zeros((n, 1 if self.std else 3, self.np), np.uint8)
        for j, (dec, ids) in enumerate(zip(self.decs, self.ids)):

            def unpack(h, ref=None):
                s = np.zeros((n, (len(ids) + 6) // 8), np.uint8)
                logical = np.empty(n, np.uint8)
                dirty = np.empty(n, np.bool_)
                lib.select_bits(
                    W[h].ctypes.data,
                    None if ref is None else W[ref].ctypes.data,
                    self.nw,
                    n,
                    ids.ctypes.data,
                    len(ids) - 1,
                    s.ctypes.data,
                    logical.ctypes.data,
                    dirty.ctypes.data,
                )
                return s, logical, dirty

            def predict(s, l):
                return (
                    dec.decode_batch(
                        s, enable_correlations=True, bit_packed_shots=True
                    )[:, 0]
                    ^ l
                )

            b = int(not self.std)
            s, l, _ = unpack(b)
            v = predict(s, l)
            result[:, b, j] = v
            if not self.std:
                for h, k in [(0, 0), (2, 2 + j)]:
                    y, t, dirty = unpack(k, b)
                    result[:, h, j] = v
                    if dirty.any():
                        result[dirty, h, j] = predict(y[dirty], t[dirty])
            if check:
                for h, k in [(0, 0)] if self.std else [(0, 0), (1, 1), (2, 2 + j)]:
                    src = np.unpackbits(W[k].view(np.uint8), axis=1, bitorder="little")
                    p = dec.decode_batch(
                        np.ascontiguousarray(src[:, ids[:-1]]), enable_correlations=True
                    )[:, 0]
                    assert np.array_equal(p ^ src[:, ids[-1]], result[:, h, j])
        return result


@lru_cache(2)
def get(key, std):
    return Sampler(key, std)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        for std in [True, False]:
            t = time.time()
            a = get(key, std)
            t1 = time.time()
            for ty in a.settings:
                n = 3000
                b = time.time()
                w, q = a.sample(ty, n, 20975135)
                c = time.time()
                a.decode(w)
                f = time.time()
                a.decode(w[:, :200].copy(), True)
                print(
                    key,
                    ty,
                    "load",
                    round(t1 - t, 2),
                    "per us",
                    round((c - b) * 1e6 / n, 1),
                    round((f - c) * 1e6 / n, 1),
                    "mean q",
                    q.mean(axis=1).round(1),
                    flush=True,
                )
