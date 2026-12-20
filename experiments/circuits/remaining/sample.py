"""Sparse independent Pauli faults with local, recursive rejection."""

import numpy as np


import ctypes, pathlib

libpath = pathlib.Path(__file__).resolve().parent / "xor.so"
merger = None
if libpath.exists():
    merger = ctypes.CDLL(str(libpath)).merge
    merger.argtypes = [ctypes.c_int64] * 2 + [ctypes.c_void_p] * 4
    merger.restype = None


def weight(u, W):
    # The mask contains all and only the fully measured checks in this subtree.
    return sum(
        (np.bitwise_count(W[:, i] & mask) for i, mask in u.words),
        np.zeros(len(W), dtype=np.uint16),
    )


def fill(rng, u, W, P):
    """Skip clean locations by geometric gaps, choose each nonidentity Pauli uniformly."""
    if not P:
        return
    for tab in (u.tab, u.ph):
        if not len(tab):
            continue
        tot = len(tab) * len(W)
        offset = -1
        avg = tot * P
        while offset + 1 < tot:
            length = max(24, int(avg + 5 * avg**0.5))
            a = offset + rng.geometric(P, length).cumsum()
            offset = a[-1]
            ix, p = divmod(a[a < tot], len(tab))
            source = 16 * p + rng.integers(1, 16, len(ix)) if tab.ndim == 3 else p
            if merger:
                assert W.flags.c_contiguous and tab.flags.c_contiguous
                assert (
                    ix.dtype == source.dtype == np.int64
                    and ix.flags.c_contiguous
                    and source.flags.c_contiguous
                )
                assert W.dtype == tab.dtype == np.uint64 and W.shape[1] == tab.shape[-1]
                merger(
                    len(ix),
                    W.shape[1],
                    W.ctypes.data,
                    tab.ctypes.data,
                    ix.ctypes.data,
                    source.ctypes.data,
                )
            else:
                np.bitwise_xor.at(W, ix, tab.reshape(-1, W.shape[1])[source])
            if offset >= tot:
                break
            avg = (tot - offset) * P


def accept(u, W, rng, policy):
    k, t, *extra = policy[u.i]
    h = weight(u, W)
    if extra:
        for i in extra[0]:
            h += ((W[:, i // 64] >> (i % 64)) & 1).astype(np.uint16)
    return (h <= k) if t == 1 else (h < k) | ((h == k) & (rng.random(len(h)) < t))


def build(m, root, n, rng, policy):
    """Resample rejected rows recursively and charge every child attempt.
    Only the visible count is passed to the tie test. No terminal data enter it.
    """

    def take(u, n):
        sub = np.zeros((n, m.nw), np.uint64)
        paid = np.zeros(n, np.int64)
        pending = np.arange(n)
        attempts = 0
        while len(pending):
            attempts += 1
            if attempts > 100000:
                raise RuntimeError(
                    "Excessive rejections. Inspect the rate and PS policy."
                )
            size = len(pending)
            V = np.zeros((size, m.nw), np.uint64)
            if u.children:
                cost = np.zeros(size, np.int64)
                for v in u.children:
                    w, q = take(v, size)
                    V ^= w
                    cost += q
            else:
                cost = len(u.S)
            fill(rng, u, V, m.p)
            paid[pending] += cost
            if not u.known or policy[u.i][0] >= 99999:
                sub[pending] = V
                break
            keep = accept(u, V, rng, policy)
            sub[pending[keep]] = V[keep]
            pending = pending[~keep]
        return sub, paid

    return take(root, n)
