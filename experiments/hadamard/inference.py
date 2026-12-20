"""Fixed-sample pointwise intervals for independent and coupled protocols."""

from math import sqrt, log, exp, inf
from scipy.special import betaincinv
import numpy as np

Z95 = 1.959963984540054


def cp(x, n, alpha):
    assert 0 <= x <= n
    return (
        0 if x == 0 else float(betaincinv(x, n - x + 1, alpha / 2)),
        1 if x == n else float(betaincinv(x + 1, n - x, 1 - alpha / 2)),
    )


def odds(t):
    return t / (1 - t) if t < 1 else inf


def ratio_est(x, y):
    return x / y if y > 0 else None


def effect(r, l, h, method):
    lo = 100 * (1 - h)
    hi = 100 * (1 - l)
    pt = 100 * (1 - r) if r is not None else None
    status = "win" if lo > 0 else ("loss" if hi < 0 else "unresolved")
    if method == "identical":
        status = "same"
    return dict(reduction=pt, lo95=lo, hi95=hi, decision=status, method=method)


def product(x, n, y, m, both=None, same=False):
    if same:
        assert (x, n) == (y, m) and x == both
        return effect(1, 1, 1, "identical")
    r = ratio_est(x / n, y / m)
    if both is not None:
        assert n == m and 0 <= both <= min(x, y)
        a, b = x - both, y - both
        discord = a + b
        if min(x, y) < 50 or discord < 30:
            # Conditional on at least one failure, bound discordance and
            # single-failure direction simultaneously. Both are binomial.
            s = cp(discord, discord + both, 0.025)
            q = cp(a, discord, 0.025)
            corners = [
                (1 - t + t * u) / (1 - t * u) if t * u < 1 else inf
                for t in s
                for u in q
            ]
            return effect(r, min(corners), max(corners), "paired exact conservative")
        var = n / (n - 1) * (discord / (x * y))
        name = "paired log ratio"
    else:
        if min(x, y) < 50:
            a, b = cp(x, x + y, 0.05)
            return effect(r, odds(a) * m / n, odds(b) * m / n, "conditional Poisson")
        var = (n - x) / (x * (n - 1)) + (m - y) / (y * (m - 1))
        name = "log ratio"
    t = Z95 * sqrt(var)
    return effect(r, r * exp(-t), r * exp(t), name)


def generator(a, h, b, w, paired=False, same=False):
    # a,b: unique binary records by product, h,w: multiplicities.
    if same:
        assert paired and np.array_equal(a, b)
        return effect(1, 1, 1, "identical")
    n, m = int(h.sum()), int(w.sum())
    va = a.sum(axis=1)
    vb = b.sum(axis=1)
    fa, fb = int(h @ va), int(w @ vb)
    r = ratio_est(fa / n, fb / m)
    if min(fa, fb) < 50 or (paired and int(h @ (va != vb)) < 30):
        # Simultaneous component bounds valid regardless of within-arm
        # and between-arm dependence. Conservative for rare events.
        p = a.shape[1]
        al = 0.05 / (2 * p)
        ax, ay = zip(*(cp(int(u), n, al) for u in h @ a))
        bx, by = zip(*(cp(int(u), m, al) for u in w @ b))
        return effect(
            r,
            sum(ax) / sum(by),
            sum(ay) / sum(bx) if sum(bx) > 0 else inf,
            "component bounds",
        )
    if paired:
        assert np.array_equal(h, w)
        v = (n / (n - 1)) * float(h @ ((va / fa - vb / fb) ** 2))
    else:
        v = (n * float(h @ (va**2)) / fa**2 - 1) / (n - 1) + (
            m * float(w @ (vb**2)) / fb**2 - 1
        ) / (m - 1)
    t = Z95 * sqrt(max(0, v))
    return effect(
        r,
        r * exp(-t),
        r * exp(t),
        "paired score log ratio" if paired else "score log ratio",
    )
