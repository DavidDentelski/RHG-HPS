from collections import defaultdict

import numpy as np
import stim

from model import data, phys, spin


def demcheck(m, j):
    P = m.p
    dem = m.circs[j].detector_error_model()
    n = len(m.ids[j]) - 1
    S = defaultdict(lambda: 1.0)
    for e in dem:
        if e.type == "error":
            ids = [
                t.val if t.is_relative_detector_id() else n for t in e.targets_copy()
            ]
            S[sum(1 << i for i in ids)] *= 1 - 2 * e.args_copy()[0]
    A = defaultdict(lambda: 1.0)
    for u in m.nodes + [m.tail]:
        for q, t in [
            (u.tab[:, 1:, :].reshape(-1, m.nw), (1 - 16 * P / 15) ** (1 / 8)),
            (u.ph, 1 - 2 * P),
        ]:
            if not len(q):
                continue
            for start in range(0, len(q), 2048):
                a = np.unpackbits(
                    q[start : start + 2048].view(np.uint8), axis=1, bitorder="little"
                )[:, m.ids[j]]
                for x in np.packbits(a, axis=1, bitorder="little"):
                    z = int.from_bytes(x.tobytes(), "little")
                    if z:
                        A[z] *= t
    assert set(A) == set(S), (m.gate, j, len(A), len(S), list(set(S) - set(A))[:4])
    err = max(abs(A[k] - S[k]) for k in S) / 2
    assert err < 1e-11
    return err


def wirecheck(m):
    # Remove the test caps; leave the incoming and outgoing data as quantum ports.
    qs = sorted(m.Q)
    ix = {q: i for i, q in enumerate(qs)}
    n = len(qs)
    I = m.ports - m.output
    wire = stim.Circuit()
    for q, i in ix.items():
        wire.append("QUBIT_COORDS", [i], phys(q, m.d, m.gate))
    wire.append("RX", [ix[q] for q in qs if q not in I])
    for g in m.gates:
        wire.append("CZ", [ix[q] for e in g for q in e])
    for s in (1, -1):
        z = [ix[q] for q in qs if spin(q, m.folds) == s]
        if z:
            wire.append("S" if s == 1 else "S_DAG", z)
    rec = {q: i for i, q in enumerate(sorted(m.Q - m.output))}
    wire.append("MX", [ix[q] for q in rec])

    def op(word, end):
        p = stim.PauliString(n)
        for b, s in enumerate(word):
            if s == "I":
                continue
            a = stim.PauliString(n)
            z = stim.PauliString(n)
            for q in m.output if end else I:
                if q[3] != b:
                    continue
                if q[0] == 1:
                    a[ix[q]] = "X"
                if q[1] == 0:
                    z[ix[q]] = "Z"
            if b or m.gate == "Y" or (end and m.gate == "H"):
                a, z = z, a
            assert a.weight == z.weight == m.d and not a.commutes(z)
            p *= dict(X=a, Z=z, Y=1j * a * z)[s]
        return p

    flows = {
        "H": [("X", "Z", 1), ("Z", "X", 1)],
        "Y": [("Y", "Y", 1)],
        "S": [("X", "Y", 1), ("Z", "Z", 1), ("Y", "X", -1)],
        "SS": [("X", "X", 1), ("Z", "Z", 1)],
        "CX": [
            ("YZ", "XY", 1),
            ("XI", "XX", 1),
            ("IZ", "ZZ", 1),
            ("ZI", "ZI", 1),
            ("IX", "IX", 1),
        ],
    }
    expected = []
    for j, (src, dst, sign) in enumerate(flows[m.gate]):
        bits = [rec[q] for q in rec if data(q) and m.logical(q, m.spec[j][1])]
        f = stim.Flow(
            input=op(src, False), output=sign * op(dst, True), measurements=bits
        )
        expected.append(f)
    assert wire.has_all_flows(expected), (m.gate, m.d, "signed logical flows failed")
    return wire


def audit(m):
    wirecheck(m)
    for j, c in enumerate(m.circs):
        assert sum(
            len(i.targets_copy()) // 2
            for i in c
            if i.name == "DEPOLARIZE2" and i.gate_args_copy() == [m.p]
        ) == sum(map(len, m.gates))
        for op in ["Z_ERROR", "MX"]:
            assert sum(
                len(i.targets_copy())
                for i in c
                if i.name == op and i.gate_args_copy() == [m.p]
            ) == len(m.Q)
        m.meta[j]["error"] = demcheck(m, j)
        dist = len(
            c.detector_error_model(decompose_errors=True).shortest_graphlike_error(
                ignore_ungraphlike_errors=True
            )
        )
        m.meta[j]["graphlike"] = dist
        assert dist == m.d, (m.gate, m.d, m.mono, j, dist)
    return m.meta
