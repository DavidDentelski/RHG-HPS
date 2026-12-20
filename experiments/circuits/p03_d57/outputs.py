"""A single simultaneous local measurement on all wires for each circuit."""

from itertools import product
import numpy as np
import stim
from circuit import Job
from frames import physical_gates, ideal_circuit
from model import data


def word(w):
    return str(w)[1:].replace("_", "I")


def make(orig, desc):
    n = orig.n
    depth = 0 if desc is None else desc["L"]
    gates = physical_gates(orig)
    # Preserve original local readout, including its X padding on identities.
    basis = "ZXZ" if depth == 0 else orig.tests[0][2].replace("I", "X")
    pref = [r[1] for r in orig.tests[1:]] if depth == 0 else [orig.tests[0][1]]
    universe = ["".join(w) for w in product(*[("I", s) for s in orig.initial])]

    def order(src):
        return (pref.index(src) if src in pref else n, n - src.count("I"), src)

    cases = []
    span = {0}
    rows = []
    compatible = []
    for src in sorted(universe, key=order):
        w = stim.PauliString(src).after(gates)
        dst = word(w)
        if not all(x in ("I", b) for x, b in zip(dst, basis)):
            continue
        mask = sum((x != "I") << i for i, x in enumerate(dst))
        compatible.append(mask)
        if mask in span:
            continue
        rows.append([int(x != "I") for x in dst])
        span |= {t ^ mask for t in span}
        cases.append((dst, src, dst))
    assert set(compatible) == span and len(cases) >= 1
    assert [c[1] for c in cases][: len(pref)] == pref
    job = Job(
        orig.name,
        n,
        orig.T,
        orig.cross,
        orig.initial,
        basis,
        cases,
        orig.input_frame,
        orig.output_frame,
        orig.folds,
    )
    job.H = H = np.array(rows, np.uint8)
    # All bit tuples and parity values are indexed with the first wire in bit 0.
    job.bits = bits = (np.arange(1 << n)[:, None] >> np.arange(n) & 1).astype(np.uint8)
    job.labels = ["".join(map(str, r)) for r in bits]
    job.valid = np.all(((bits @ H.T) % 2) == (np.array(job.signs) == -1), axis=1)
    job.ideal = job.valid.astype(float) / job.valid.sum()
    assert job.valid.sum() == 2 ** (n - len(rows))
    # Cross-check the entire ideal output law using the intended logical circuit.
    ideal = ideal_circuit(desc)
    for q, b in enumerate("ZZZ" if not depth else basis):
        if b == "Y":
            ideal.append("S_DAG", [q])
        if b != "Z":
            ideal.append("H", [q])
    state = stim.Tableau.from_circuit(ideal).to_state_vector(endian="little")
    assert np.allclose(np.abs(state) ** 2, job.ideal, atol=1e-7)
    # Canonical syndrome-to-bit correction. All preimages differ by a symmetry
    # of the ideal output. No sampled output or intended sign enters this table.
    job.translate = np.array(
        [
            bits[np.where(np.all((bits @ H.T) % 2 == s, axis=1))[0][0]]
            for s in bits[: 1 << len(H), : len(H)]
        ]
    )
    # Individual backward measurement webs are allowed to be random at input.
    singles = []
    for i, b in enumerate(basis):
        end = "I" * i + b + "I" * (n - i - 1)
        start = word(stim.PauliString(end).before(gates))
        singles.append((str(i), start, end))
    aux = Job(
        orig.name, n, orig.T, orig.cross, "?" * n, basis, singles, folds=orig.folds
    )
    job.single_maps = aux.maps
    for k, h in enumerate(H):
        for xy, val in job.maps[k].items():
            assert sum(v[xy] for v, t in zip(aux.maps, h) if t) % 2 == val
    return job


def bind(m, A, M, S, C):
    """Attach individual bit readouts to the common physical record."""
    job = m.job
    m.bitsites = [
        frozenset(
            q
            for q in A
            if data(q) and v[q[3], q[2]] and (q[1] == 0 if q[2] % 2 else q[0] == 1)
        )
        for v in job.single_maps
    ]
    m.bitids = []
    for s in m.bitsites:
        if s not in m.sigs:
            m.sigs.append(s)
        m.bitids.append(m.sigs.index(s))
    for h, ids in zip(job.H, m.ids):
        val = set()
        for s, use in zip(m.bitsites, h):
            if use:
                val.symmetric_difference_update(s)
        assert val == m.sigs[ids[-1]]
    c = m.full[0][:-1]
    assert c.num_observables == 0
    idx = {q: i - len(M) for i, q in enumerate(M)}
    for j, s in enumerate(m.bitsites + [m.sigs[ids[-1]] for ids in m.ids]):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(idx[q]) for q in sorted(s)], j)
    m.readout = c
    full_order = {S[q]: i for i, q in enumerate(m.det + sorted(C - set(m.det)))}
    m.det_idx = [[full_order[m.sigs[i]] for i in ids[:-1]] for ids in m.ids]


def pack(x):
    return x.astype(np.int64) @ (1 << np.arange(x.shape[1]))


def histogram(job, delta, pred):
    # Shot frame relative to a fixed ideal reference. Decode before applying
    # the fixed reference shift, which handles negative logical generators.
    raw = delta.astype(np.uint8) ^ job.bits[np.where(job.valid)[0][0]]
    out = raw ^ job.translate[pack(pred)]
    z = pack(out)
    bad = (delta @ job.H.T % 2) ^ pred
    assert np.array_equal(~job.valid[z], bad.any(axis=1))
    return np.bincount(z, minlength=len(job.bits)), np.bincount(
        pack(bad), minlength=2 ** len(job.H)
    )
