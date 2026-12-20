import csv, io, math

from output import DATA as HERE

R = HERE


def read(file):
    return list(csv.DictReader(io.StringIO(file.read_text(encoding="utf-8-sig"))))


def key(r):
    return int(r["T"]), int(r["d"]), round(float(r["p"]) * 1000)


def arm(a):
    if "n" in a:
        keys = "n X Z both"
    else:
        assert a["complete"] == "True" and a["accepted"] == a["target"]
        keys = "accepted X_fail Z_fail both_fail"
    n, x, z, b = [int(a[k]) for k in keys.split()]
    assert 0 <= b <= min(x, z) and 25 <= x + z - b <= n
    u = (x + z) / (2 * n)
    return (n, x, z, b), u, ((x + z + 2 * b) / 4 - n * u * u) / (n * (n - 1) * u * u)


def collect():
    """Restore per-draw moments from marginal and joint failure counts."""
    grid, variants = {}, []
    for r in read(HERE / "measurements.csv"):
        t, d, p = (int(r[k]) for k in ("T", "d", "p_per_mille"))

        def counts(a):
            return arm({k: r[a + "_" + k.lower()] for k in ("n", "X", "Z", "both")})

        ps, u, s = counts("ps")
        std, v, w = counts("std")
        z = 1.96 * math.sqrt(s + w)
        red, lo, hi = 1 - u / v, 1 - u / v * math.exp(z), 1 - u / v * math.exp(-z)
        assert all(
            abs(float(r[k]) - x) < 1e-10
            for k, x in zip(
                ("red", "low", "high", "ps_LER", "std_LER"), (red, lo, hi, u, v)
            )
        )
        b, peak, cap = (int(r[k]) for k in ("B", "peak", "cap"))
        assert float(r["upper"]) <= b == t * (3 * (d + 2) * (d + 1) + 1) and peak <= cap
        x = dict(
            T=t,
            d=d,
            p_per_mille=p,
            ps=ps,
            std=std,
            ps_LER=u,
            std_LER=v,
            red=red,
            low=lo,
            high=hi,
            levels=r["active_checks"] or r["series"],
            mean=float(r["mean"]),
            B=b,
            peak=peak,
            cap=cap,
        )
        if r["series"] == "primary":
            grid[t, d, p] = x
        else:
            variants.append(x)
    assert len(grid) == 117 and len(variants) == 5
    assert all(r["low"] > 0 for r in grid.values())
    return grid, variants


def entry(r):
    t, d, p = r["T"], r["d"], r["p_per_mille"]

    def pair(x, y):
        return f"{x:,}/{y:,}"

    return (
        " & ".join(
            [
                str(t),
                f"0.{p}",
                "$" + str(d) + r"\to " + str(d + 2) + "$",
                str(r["levels"]),
                f"{r['ps'][0] / 1e6:g}/{r['std'][0] / 1e6:g}",
                pair(round(r["mean"]), r["B"]),
                pair(r["peak"], r["cap"]),
                f"{1e6 * r['ps_LER']:.2f}",
                f"{1e6 * r['std_LER']:.2f}",
                "$"
                + f"{100 * r['red']:.1f}\\,[{100 * r['low']:.1f},{100 * r['high']:.1f}]"
                + "$",
            ]
        )
        + r"\\"
    )
