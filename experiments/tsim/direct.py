"""Construct and decode the two branches. Running this module checks ideal and noisy circuits."""

import time

import injection_graph
import numpy as np
import teleport_graph
import tsim
import worker


def graph(m, b, noisy):
    if m.job.name == "inject":
        return injection_graph.make(m.d, False, 1, b, physical=m, noise=noisy)
    return teleport_graph.make(m, noise=noisy, bit=b, phase=0, feed=True)


def decode(m, lab, D, O, b):
    inj = m.job.name == "inject"
    a = lab.index("control" if inj else "d0")
    k = lab.index("out" if inj else "d1")
    assert not np.any(D[:, :a])
    pred = [
        m.dec[j].decode_batch(np.ascontiguousarray(data), enable_correlations=True)[
            :, 0
        ]
        for j, data in [(0, D[:, a:k]), (1 + b if inj else 1, D[:, k:])]
    ]
    if inj:
        take = (O[:, 0] ^ pred[0]) == b
        fail = O[:, 1] ^ pred[1] ^ bool(b)
    else:
        take = pred[1] == b
        fail = O[:, 1] ^ pred[0]
    return take, fail, D[:, a:k], D[:, k:]


if __name__ == "__main__":
    print("Tsim", tsim.__version__)
    N = 4096
    for i, name in enumerate(["inject", "teleport"]):
        m = worker.Model(worker.circuit({"study": name}, None), 7, 0.005, True)
        for noisy in (False, True):
            retained = errors = 0
            for br in (0, 1):
                t = time.monotonic()
                seed = 482735019 + i * 10 + 2 * int(noisy) + br
                c, lab, size = graph(m, br, noisy)
                sm = c.compile_detector_sampler(seed=seed, device="cpu")
                D, O = sm.sample(N if noisy else 512, separate_observables=True)
                take, fail, *_ = decode(m, lab, D, O, br)
                if not noisy:
                    assert not D.any() and not fail[take].any()
                retained += int(take.sum())
                errors += int(fail[take].sum())
                print(
                    name,
                    br,
                    noisy,
                    seed,
                    size,
                    sm.stats.error_channel_bits,
                    int(take.sum()),
                    int(fail[take].sum()),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
            print("aggregate", name, noisy, retained, errors, errors / retained)
