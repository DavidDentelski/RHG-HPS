"""Rotated-line initialization, repeated ideal checks and the full MBQC logical measurement in tsim."""

import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[k] = "1"
import numpy as np
import stim
import tsim
from worker import circuit


def magic():
    return circuit({"study": "inject"}, None)


from collections import Counter

from model import checks, data, fold_edges, kind, mirror, nbr, patch, spin


def make(d, bell, inv, br, physical=None, noise=True):
    assert not bell
    job = magic()
    j = br + 1
    end = job.T - 1
    blocks = range(job.n)
    last = job.n - 1
    c = tsim.Circuit()
    ids = {}
    rec = {}
    synd = []
    labels = []
    size = Counter()

    def prep(s, key):
        s = sorted(s)
        assert set(s).isdisjoint(ids)
        for q in s:
            ids[q] = len(ids)
        c.append("RX", [ids[q] for q in s])
        size[key] += len(s)

    def cz(E):
        if E:
            c.append("CZ", [ids[q] for e in E for q in e])

    def measure(s):
        s = sorted(s)
        for q in s:
            assert q not in rec
            rec[q] = len(rec)
        c.append("MX", [ids[q] for q in s])

    def recbit(q):
        return stim.target_rec(rec[q] - len(rec))

    def correct(axis, bits, q):
        for x in sorted(bits):
            c.append("C" + axis, [recbit(x), ids[q]])
            if physical is not None and axis == "X" and q[2] == 0:
                # The bulk CZs were already applied. Propagate this ideal frame update.
                for r in sorted(nbr(q) & physical.Q):
                    c.append("CZ", [recbit(x), ids[r]])

    def adj(S):
        return [(q, r) for q in sorted(S) for r in sorted(nbr(q) & S) if q < r]

    def stabilise(b):
        # Shift a random stabilizer syndrome to + without moving X_L or Z_L.
        D = sorted(q for q in ids if q[2:] == (0, b) and data(q))
        for t, axis in [(-1, "Z"), (-2, "X")]:
            anc = sorted(q for q in ids if q[2:] == (t, b) and not data(q))
            matrix = np.array(
                [[int((*q[:2], t, b) in nbr(a)) for q in D] for a in anc]
                + [[int(q[0] == 1 if t == -1 else q[1] == 0) for q in D]],
                dtype=np.uint8,
            )
            r = matrix.copy()
            trans = np.eye(len(r), dtype=np.uint8)
            piv = []
            for i in range(len(r)):
                z = np.argwhere(r[i:])[0]
                k = i + z[0]
                col = z[1]
                for M in (r, trans):
                    M[[i, k]] = M[[k, i]]
                rows = np.where(r[:, col])[0]
                rows = rows[rows != i]
                for M in (r, trans):
                    M[rows] ^= M[i]
                piv.append(col)
            assert np.array_equal((matrix[:, piv] @ trans) % 2, np.eye(len(r)))
            for ii, col in enumerate(piv):
                s = set()
                for k in np.where(trans[ii, :-1])[0]:
                    a = anc[k]
                    s.add(a)
                    if t == -2:
                        s ^= {(*q[:2], -1, b) for q in D if (*q[:2], -2, b) in nbr(a)}
                correct(axis, s, D[col])

    if physical is not None:
        assert physical.d == d and physical.job.name == job.name
        prep(physical.Q, "wire")
        if noise:
            c.append("Z_ERROR", [ids[q] for q in sorted(physical.Q)], physical.p)
        for g in physical.gates:
            cz(g)
            if noise:
                c.append("DEPOLARIZE2", [ids[q] for e in g for q in e], physical.p)
    for b in blocks:
        # Target uses a horizontal line in the swapped logical frame.
        # For the inverse data state start one plane earlier with the dual line.
        vert = inv and b == 0
        start = -7 if vert else -6
        S, C = patch(d, start, -1, b)
        future = {(*q[:2], 0, b) for q in S if data(q)}
        prep(S, "ideal_prefix")
        if physical is None:
            prep(future, "wire")
        if b == last or vert:
            line = [
                (1, i, start - 1, b) if vert else (i + 1, 0, start - 1, b)
                for i in range(2 * d - 1)
            ]
            prep(line, "rotated_line")
            assert all(kind(q) in (1, 2) for q in line)
            joins = [(q, (*q[:2], start, b)) for q in line[::2]]
            cz(list(zip(line[:-1], line[1:])) + joins)
            c.append("T_DAG" if vert else "T", [ids[line[d - 1]]])
            measure(line)
            for i, (_, v) in enumerate(joins):
                a, h = sorted([2 * i, d - 1])
                correct("Z", line[a + 1 : h : 2], v)
            correct("X", line[::2], joins[d // 2][1])
        cz(adj(S) + [((x, y, -1, b), q) for q in sorted(future) for x, y in [q[:2]]])
        measure(S)
        for q in sorted(C):
            if q[2] == -1:
                continue
            synd.append(nbr(q) & S)
            labels.append(
                "init"
                if q[2] == start
                else ("repeat" if q[2] <= start + 2 else "guard")
            )
        stabilise(b)
        # Teleportation frame for the canonical pair of logical strings.
        for x in range(1, 2 * d, 2):
            correct(
                "Z",
                [q for q in S if data(q) and q[2] % 2 == 0 and q[0] == 1],
                (x, 0, 0, b),
            )
        for y in range(0, 2 * d - 1, 2):
            correct(
                "X",
                [q for q in S if data(q) and q[2] % 2 == 1 and q[1] == 0],
                (1, y, 0, b),
            )
    S = set()
    C = set()
    for b in blocks:
        U, V = patch(d, 0, job.spec[j][1][b][1], b)
        S.update(U)
        C.update(V)
    prep({q for q in S if q not in ids and q[2] <= end}, "wire")
    prep({q for q in S if q[2] > end}, "readout")
    assert size["wire"] == job.n * job.T * (3 * d * (d - 1) + 1)
    add = job.spec[j][2]
    cross = [
        (q, mirror(q)[:3] + (job.links[q[3], q[2]],))
        for q in sorted(S)
        if data(q) and (q[3], q[2]) in job.links and q[3] < job.links[q[3], q[2]]
    ]
    edges = adj(S) + cross + fold_edges(S, add)
    if physical is None:
        cz(edges)
    else:
        assert {frozenset(e) for e in edges if set(e) <= physical.Q} == {
            frozenset(e) for g in physical.gates for e in g
        }
        cz([e for e in edges if not set(e) <= physical.Q])
        if noise:
            c.append("Z_ERROR", [ids[q] for q in sorted(physical.Q)], physical.p)
    for q in sorted(S):
        if spin(q, add):
            c.append("S" if spin(q, add) == 1 else "S_DAG", [ids[q]])
    measure(S)
    assert len(rec) == len(ids)
    for q, v in sorted(checks(S, C, add, job.links).items()):
        if any(job.maps[idx][q[3], q[2]] for idx in [0, j]):
            synd.append(v)
            labels.append("body")
    if physical is not None:
        k = labels.index("body")
        labels = labels[:k]
        synd = synd[:k]
        for a in (0, j):
            for i in physical.ids[a][:-1]:
                synd.append(physical.sigs[i] & S)
                labels.append("control" if not a else "out")
    for v in synd:
        c.append("DETECTOR", [recbit(q) for q in sorted(v)])
    for k, idx in enumerate([0, j]):
        v = [
            q
            for q in sorted(S)
            if data(q)
            and job.maps[idx][q[3], q[2]]
            and (q[1] == 0 if q[2] % 2 else q[0] == 1)
        ]
        c.append("OBSERVABLE_INCLUDE", [recbit(q) for q in v], k)
    return c, labels, dict(size)
