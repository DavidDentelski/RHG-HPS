"""Exact open-wire checks for the RHG CZ, phase, X-measurement construction."""
import stim
from model import data, spin


def wirecheck(m):
    qs = sorted(m.Q)
    ix = {q: i for i, q in enumerate(qs)}
    incoming = m.ports - m.output
    measured = m.Q - m.output
    gates = stim.Circuit()
    for layer in m.gates:
        gates.append("CZ", [ix[q] for e in layer for q in e])
    for s in (1, -1):
        group = [ix[q] for q in qs if spin(q, m.folds) == s]
        if group:
            gates.append("S" if s == 1 else "S_DAG", group)

    def op(word, boundary):
        p = stim.PauliString(len(qs))
        for b, letter in enumerate(word):
            if letter == "I":
                continue
            x, z = stim.PauliString(len(qs)), stim.PauliString(len(qs))
            for q in boundary:
                if q[3] == b:
                    if q[0] == 1:
                        x[ix[q]] = "X"
                    if q[1] == 0:
                        z[ix[q]] = "Z"
            assert x.weight == z.weight == m.d and not x.commutes(z)
            p *= {"X": x, "Z": z, "Y": 1j * x * z}[letter]
        return p

    assert len(m.job.tests) == len(m.job.signs) == len(m.spec)
    for j, ((_, src, dst), sign) in enumerate(zip(m.job.tests, m.job.signs)):
        observable = sign * op(dst, m.output)
        for q in measured:
            if data(q) and m.logical(q, m.spec[j][1]):
                observable[ix[q]] = "X"
        # Pull the signed output times its measured parity back to the open
        # input. After cancelling the requested input operator the only
        # allowed factors are +X stabilizers of the freshly prepared sites.
        residue = observable.before(gates) * op(src, incoming)
        assert residue.sign == 1 and not residue.to_numpy()[1].any(), (m.gate, j, "phase")
        assert all(residue[ix[q]] == 0 for q in incoming), (m.gate, j, "input")
