"""Exact cutset conditioning on fresh Fourier indices. Unweighted scores only."""

from pathlib import Path
import hashlib, json
import numpy as np
import itertools


def schedule(fs, keep):
    old = set().union(*(set(s) for s, v in fs)) - set(keep)
    near = {i: set() for i in old}
    for s, v in fs:
        for i in old.intersection(s):
            near[i].update(s)
    seq = []
    while near:
        i = min(near, key=lambda j: (len(near[j]), j))
        adj = near.pop(i)
        seq.append((i, adj.copy()))
        adj.discard(i)
        for j in adj:
            if j in near:
                near[j].discard(i)
                near[j].update(adj)
    return seq


def slice_mass(fs, keep, width=21):
    from budget import multiply

    seq = schedule(fs, keep)

    def contract(fs, idx, keep):
        while idx < len(seq):
            i = seq[idx][0]
            group = [f for f in fs if i in f[0]]
            axes = set().union(*(s for s, v in group))
            if len(axes) > width:
                need = len(axes) - width
                candidates = set(keep) & axes
                if len(candidates) < need:
                    raise RuntimeError(
                        "No small fresh separator for the requested fit."
                    )
                # Fix overlapping output labels. No sum or renormalization on a fresh label.
                ids = sorted(
                    candidates,
                    key=lambda j: (
                        -sum(2 ** len(scope) for _, scope in seq[idx:] if j in scope),
                        j,
                    ),
                )[:need]
                lower = tuple(k for k in keep if k not in ids)
                z = np.empty((2,) * len(keep))
                for bits in itertools.product((0, 1), repeat=len(ids)):
                    fixed = dict(zip(ids, bits))
                    values = []
                    for s, v in fs:
                        if not fixed.keys().isdisjoint(s):
                            v = v[tuple(fixed.get(k, slice(None)) for k in s)]
                            s = tuple(k for k in s if k not in fixed)
                        values.append((s, v))
                    z[tuple(fixed.get(k, slice(None)) for k in keep)] = contract(
                        values, idx, lower
                    )
                return z
            fs = [f for f in fs if i not in f[0]]
            a, x = multiply(group, [i])
            fs.append((tuple(j for j in a if i != j), x.mean(axis=a.index(i))))
            del x, group
            idx += 1
        keys, z = multiply(fs, keep)
        assert keys == keep
        return z

    assert len(keep) <= 22 and len(seq) > 0
    v = contract(fs, 0, tuple(keep))
    for axis in range(len(keep)):
        tmp = np.moveaxis(v, axis, 0)
        a, b = tmp[0].copy(), tmp[1].copy()
        tmp[0] = (a + b) / 2
        tmp[1] = (a - b) / 2
    assert v.min() > -1e-12
    return np.bincount(
        np.bitwise_count(np.arange(v.size, dtype=np.uint64)),
        weights=v.clip(min=0).ravel(),
        minlength=len(keep) + 1,
    )


def lookup(fs, keep):
    # Translation-invariant exact key includes every factor value and local index.
    universe = sorted(set(keep).union(*(s for s, v in fs)))
    local = {k: i for i, k in enumerate(universe)}
    tables = sorted(
        (tuple(local[k] for k in s), v.astype("<f8").tobytes().hex()) for s, v in fs
    )
    key = hashlib.sha256(
        json.dumps([[local[k] for k in keep], tables], separators=(",", ":")).encode()
    ).hexdigest()
    path = Path(__file__).resolve().parent / "exact_cache" / (key + ".json")
    if path.exists():
        record = json.loads(path.read_text())
        assert record["factor_hash"] == key
        return np.array(record["mass"])
    from common import save

    print("Slicing Fourier labels for", key, flush=True)
    mass = slice_mass(fs, keep)
    save(path, dict(factor_hash=key, mass=mass.tolist()))
    return mass
