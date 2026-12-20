"""RHG noise interface for Fig. 9 using bloqade-tsim==1.1.0, CPU.

Supply noise from the published local retry sampler to Tsim's compiled noisy RHG graph.
Only the noise source is replaced. Tsim samples the quantum part of every accepted shot.
"""

import hashlib
from unittest.mock import patch

import numpy as np
import tsim.sampler as sampler
from direct import decode, graph
from tsim.statevector.shots import shot_layout


class MapBits:
    def word_tables(self, src, dest):
        return src, dest


def compile_tsim(m, br, seed):
    c, labels, size = graph(m, br, True)
    prep = sampler.prepare_graph
    graphs = []

    def record(*args, **kw):
        g = prep(*args, **kw)
        graphs.append(g)
        return g

    with patch.object(sampler, "prepare_graph", record):
        sm = c.compile_detector_sampler(seed=seed, device="cpu")
    assert len(graphs) == 1
    g = graphs[0]
    assert sm._shots is not None and sm._shots.layout.components
    layout = shot_layout(sm._program, MapBits())
    assert layout.num_words == sm._shots.layout.num_words
    src, dst = layout.noise
    # Use Tsim's actual compiled map from physical Pauli channel bits to
    # shot words, including non-Clifford component inputs and sign offsets.
    cov = [0] * g.error_transform.shape[1]
    for k, j in zip(src, dst, strict=True):
        for i in g.error_transform.rows[k]:
            cov[i] ^= 1 << int(j)
    qlist = sorted(m.Q)
    edges = [edge for layer in m.gates for edge in layer]
    assert len(cov) == 2 * len(qlist) + 4 * len(edges)
    assert [len(a) for a in g.channel_probs] == [2] * len(qlist) + [16] * len(edges) + [
        2
    ] * len(qlist)
    prep_z = dict(zip(qlist, cov[: len(qlist)]))
    meas_z = dict(zip(qlist, cov[-len(qlist) :]))
    assert len(set(edges)) == len(edges)
    after_cz = {e: len(qlist) + 4 * i for i, e in enumerate(edges)}

    def words(n):
        return np.frombuffer(
            n.to_bytes(8 * layout.num_words, "little"), dtype=np.uint64
        )

    width = m.nw
    # Tsim orders Pauli bits as ZI, XI, IZ, IX. The archived sampler
    # uses XI, ZI, IX, IZ. Each proposal carries both representations.
    for u in m.nodes + [m.tail]:
        sites = [e for layer in reversed(u.gates) for e in layer]
        assert len(sites) == len(u.tab)
        ext = np.zeros((len(sites), 16, layout.num_words), np.uint64)
        idx = np.array([after_cz[e] for e in sites], dtype=int)
        for j, b in enumerate((1, 0, 3, 2)):
            if len(sites):
                col = np.stack([words(cov[i + b]) for i in idx])
                ext[:, 1 << j : 2 << j] = ext[:, : 1 << j] ^ col[:, None, :]
        ph = [meas_z[q] for q in u.meas]
        if not u.children:
            ph.extend(prep_z[q] for q in sorted(u.S))
        extra = np.array([words(n) for n in ph], dtype=np.uint64).reshape(
            -1, layout.num_words
        )
        assert len(u.ph) == len(extra)
        u.tab = np.concatenate((u.tab, ext), axis=-1)
        u.ph = np.concatenate((u.ph, extra), axis=-1)
    m.nw += layout.num_words
    return sm, labels, width, hashlib.sha256(str(c).encode()).hexdigest()


def sample(m, sm, lab, br, words, width):
    n = len(words)
    given = words[:, width:]
    sent = 0

    def feed(out, tables, seeds):
        nonlocal sent
        out[:] = given[sent : sent + len(out)]
        sent += len(out)

    with patch.object(sm._channel_sampler, "sample_words", feed):
        D, O = sm.sample(n, separate_observables=True)
    assert sent == n
    take, fail, x, z = decode(m, lab, D, O, br)
    packed = np.unpackbits(
        np.ascontiguousarray(words[:, :width]).view("u1"), axis=1, bitorder="little"
    )
    for j, received in [(0, x), (1 + br if m.job.name == "inject" else 1, z)]:
        expected = packed[:, m.ids[j][:-1]]
        assert np.array_equal(received, expected), (
            m.job.name,
            j,
            expected.shape,
            received.shape,
            np.sum(expected != received),
        )
    return take, fail
