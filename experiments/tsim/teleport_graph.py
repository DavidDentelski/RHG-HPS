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


def teleport():
    return circuit({"study": "teleport"}, None)


from collections import Counter

from model import data, kind, nbr, patch


def make(physical, noise=False, bit=0, phase=0, feed=True):
    job = teleport()
    d = physical.d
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
        # Ordinary magic source and Hadamard-swapped logical zero receiver.
        vert = b == 0
        start = -7 if vert else -6
        S, C = patch(d, start, -1, b)
        future = {(*q[:2], 0, b) for q in S if data(q)}
        prep(S, "ideal_prefix")
        if physical is None:
            prep(future, "wire")
        if vert:
            line = [
                (1, i, start - 1, b) if vert else (i + 1, 0, start - 1, b)
                for i in range(2 * d - 1)
            ]
            prep(line, "rotated_line")
            assert all(kind(q) in (1, 2) for q in line)
            joins = [(q, (*q[:2], start, b)) for q in line[::2]]
            cz(list(zip(line[:-1], line[1:])) + joins)
            c.append("T", [ids[line[d - 1]]])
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
    # One perfect output layer returns the receiver to its ordinary logical frame.
    t9 = job.T
    suffix, holes = patch(d, t9, t9, 1)
    D = {q for q in suffix if data(q)}
    prep(suffix, "readout")
    S = physical.Q | suffix
    cz(adj(suffix) + [((x, y, end, 1), (x, y, t9, 1)) for x, y, _, _ in sorted(D)])
    if noise:
        c.append("Z_ERROR", [ids[q] for q in sorted(physical.Q)], physical.p)
    measure(S - D)
    # The missing end checks use nondestructive X stabilizer measurements.
    # Receiver logical X and Z both survive until the T-basis rotation.
    xline = sorted(q for q in D if q[1] == 0)
    zline = sorted(q for q in D if q[0] == 1)
    assert len(xline) == len(zline) == d and set(xline) & set(zline) == {xline[0]}
    used = {}
    for h in sorted(holes):
        sup = frozenset(nbr(h) & D)
        assert len(sup) in (3, 4) and len(sup & set(zline)) % 2 == 0
        seq = []
        for q in sorted(sup):
            seq.extend([stim.target_x(ids[q]), stim.target_combiner()])
        c.append("MPP", seq[:-1])
        rec[h] = len(rec)
        used[sup] = h
    assert len(used) == d * (d - 1)
    for j in (0, 1):
        for i in physical.ids[j][:-1]:
            terms = physical.sigs[i] & S
            if j == 1:
                # In a destructive virtual X readout the last parity is closed
                # at t=8. Here the surviving port has been teleported to t=9.
                # Complete its terminal X check with the new Z ancilla record.
                cand = {
                    (*q[:2], t9, 1)
                    for q in terms
                    if q[3] == 1 and q[2] == end - 1 and not data(q)
                }
                if any(q[2] == end and data(q) and q[3] == 1 for q in terms):
                    assert len(cand) == 1 and cand <= suffix - D
                    terms = terms | cand
            if terms & D:
                terms = (terms - D) | {used[terms & D]}
            synd.append(terms)
            labels.append("d" + str(j))
    # Unencode a canonical logical pair without fixing the syndrome of the
    # terminal patch by hand. All other logical information is traced out.
    corner = xline[0]
    assert zline[0] == corner
    for q in xline[1:]:
        c.append("CX", [ids[corner], ids[q]])
    for q in zline[1:]:
        c.append("CX", [ids[q], ids[corner]])
    # Source X readout in the transported frame. Its backward image also
    # includes the receiver's logical X before the transversal gate.
    m = {
        q
        for q in physical.Q
        if data(q)
        and (
            (q[3] == 0 and q[2] % 2 == 0 and q[0] == 1)
            or (q[3] == 1 and q[2] < 4 and q[2] % 2 == 1 and q[1] == 0)
        )
    }
    phase_terms = physical.sigs[physical.ids[0][-1]] & physical.Q
    bit_terms = physical.sigs[physical.ids[1][-1]] & physical.Q
    assert phase_terms ^ m == {
        q for q in physical.Q if q[3] == 1 and q[2] % 2 == 1 and data(q) and q[1] == 0
    }
    correct("X", bit_terms, corner)
    correct("Z", phase_terms ^ m, corner)
    if feed:
        correct("Z", m, corner)
    if bit:
        c.append("X", [ids[corner]])
    if phase:
        c.append("Z", [ids[corner]])
    c.append("T_DAG", [ids[corner]])
    measure([corner])
    for v in synd:
        c.append("DETECTOR", [recbit(q) for q in sorted(v)])
    c.append("OBSERVABLE_INCLUDE", [recbit(q) for q in sorted(m)], 0)
    c.append("OBSERVABLE_INCLUDE", [recbit(corner)], 1)
    return c, labels, dict(size)
