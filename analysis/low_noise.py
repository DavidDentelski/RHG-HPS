"""Rebuild the two low-noise memory tables and figure from completed runs."""

import hashlib
import json
import math
from statistics import median

from measurements import HERE, R, arm, read
from plots import plt, setup, series, reduction, ink, savefig
from matplotlib.lines import Line2D

RULE = "4be2b5eb6de09cde737e1de47bedceaa3c989df2aa00d06c5b7b269d9bd2472b"
TIMES = range(4, 17)
SPARSE = (8, 12, 16)
RATES = (20, 25)  # p in units of 0.01 percent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_share(plan):
    """Weighted share v for one frozen schedule, counting each check once."""
    from audit_saturation import model, hashes

    t, d = plan["T"], plan["d"]
    assert plan["rule"] == RULE and not plan.get("truncated")
    m = model(t, d, plan["rate"])
    assert list(hashes(m)) == plan["ps"] and m.k == (t - 2) * d * (d - 1)
    passed = {}
    for i, (k, f) in plan["tests"].items():
        accept_one = 0 if k == 0 else f if k == 1 else 1
        for j in m.nodes[int(i)].known:
            assert 0 <= j < m.k
            passed[j] = passed.get(j, 1.0) * accept_one
    weights = [1 - q for q in passed.values()]
    assert len(weights) == plan["checks"]
    # Full interior layers and two half-weight exterior faces.
    v = math.fsum(weights) / ((t - 1) * d * (d - 1))
    if (t, plan["rate"]) == (8, 2) and d in (7, 9):
        strict = sum(w == 1 for w in weights)
        assert (strict, len(weights) - strict, round(100 * v, 1), round(d * v, 2)) == {
            7: (133, 11, 45.8, 3.20),
            9: (194, 15, 41.0, 3.69),
        }[d]
    return v


def check_crossovers(rows, grid):
    """Interpolate R=0 once per duration with p expressed in percent."""
    crossings = []
    for t in TIMES:
        points = [
            (0.20, rows[t, 5, 20]["red"]),
            (0.25, rows[t, 5, 25]["red"]),
            (0.30, float(grid[t, 5, 3]["red"])),
        ]
        (value,) = (
            p - r * (q - p) / (s - r)
            for (p, r), (q, s) in zip(points, points[1:])
            if r < 0 < s
        )
        crossings.append(value)
    stats = min(crossings), median(crossings), max(crossings)
    assert tuple(round(x, 3) for x in stats) == (0.226, 0.261, 0.288)
    print("Interpolated 5 to 7 crossover (%) min, median, max", stats)


def small():
    path = HERE / "low_noise_d5.csv"
    assert (
        digest(path)
        == "29e1e23d1cc6fe33ddfa457bddb81a6c14a1920cdef52d4d77c94a29c3621ef5"
    )
    # Only one d=5 setting allows an isolated event to pass an active test.
    src = HERE / "low_noise_d5_T5_p0250.json"
    assert (
        digest(src)
        == "8fe4eca69025272b22399ee25b7560c40300073b05a03723e6f4060d28b24004"
    )
    plan = json.loads(src.read_bytes())
    for r in read(path):

        def counts(a):
            return arm({k: r[a + "_" + k.lower()] for k in ("n", "X", "Z", "both")})

        t, d, p = int(r["T"]), int(r["d"]), round(float(r["rate"]) * 10)
        checks = int(r["active_checks"])
        saturated = r["saturated"] == "True"
        assert d == 5 and saturated == ((t, p) != (5, 25))
        if saturated:
            v = checks / ((t - 1) * d * (d - 1))
        else:
            assert (plan["T"], plan["d"], plan["rate"], plan["checks"]) == (
                t,
                d,
                p / 10,
                checks,
            )
            assert plan["expected"] == float(r["expected_preps"])
            v = check_share(plan)
        yield (
            (t, d, p),
            counts("ps"),
            counts("std"),
            dict(
                checks=checks,
                saturated=saturated,
                v=v,
                mean=float(r["mean_preps"]),
                upper=float(r["mean_preps"]) + 1.96 * float(r["preps_se"]),
                B=int(r["budget"]),
                peak=int(r["peak"]),
                cap=int(r["cap"]),
                ref=[
                    float(r[k])
                    for k in ("ps_LER", "std_LER", "reduction", "low95", "high95")
                ],
            ),
        )


def large(d, suffix=""):
    path = R / f"low_p_d{d}{suffix}_v1"
    receipt = json.loads((path / "recheck.json").read_bytes())
    study = json.loads((path / "study.json").read_bytes())
    report = json.loads((path / "report.json").read_bytes())
    assert receipt["verified"] and not report["smoke"]
    assert receipt["report"] == digest(path / "report.json")
    assert receipt["study"] == report["study"] == study["sha256"]
    assert receipt["draws"] == report["draws"] == report["target"]
    assert len(report["cases"]) == receipt["cases"] == len(study["data"]["rows"])
    for a in study["data"]["rows"]:
        t, p = a["T"], round(10 * a["rate"])
        assert a["d"] == d and a["rule"] == RULE and not a.get("truncated")
        r = report["cases"][f"T{t}_d{d}_p{p * 10:04d}"]
        assert (r["T"], r["d"], r["ref_d"], r["p"]) == (t, d, d + 2, p / 10000)
        assert a["n"] == r["ps"]["accepted"] == r["std"]["accepted"]
        assert a["budget"] == r["std_preparations"] and a["checks"] == r["checks"]
        assert a["peak"] == r["ps_peak"] and a["cap"] == r["std_peak"]
        assert a["saturated"] == all(k == 0 for k, f in a["tests"].values())

        def counts(a):
            assert a["complete"] is True
            return arm(dict(a, complete=str(a["complete"])))

        yield (
            (t, d, p),
            counts(r["ps"]),
            counts(r["std"]),
            dict(
                checks=a["checks"],
                saturated=a["saturated"],
                B=a["budget"],
                v=check_share(a),
                mean=r["ps_preparations"],
                upper=r["ps"]["prep_high95"],
                peak=a["peak"],
                cap=a["cap"],
                ref=[
                    r[k]
                    for k in (
                        "ps_LER",
                        "std_LER",
                        "LER_reduction",
                        "reduction_low95",
                        "reduction_high95",
                    )
                ],
            ),
        )


def collect_low():
    rows = {}
    grid = {
        (int(r["T"]), int(r["d"]), int(r["p_per_mille"])): r
        for r in read(HERE / "measurements.csv")
        if r["series"] == "primary"
    }
    assert [
        round(100 * median(float(r["red"]) for k, r in grid.items() if k[2] == p), 1)
        for p in (3, 4, 5)
    ] == [31.0, 46.6, 49.7]
    for key, (ps, u, s), (std, v, w), r in [
        *small(),
        *large(7),
        *large(9),
        *large(9, "_025"),
    ]:
        t, d, p = key
        assert key not in rows and r["peak"] <= r["cap"]
        assert r["mean"] <= r["upper"] < r["B"] == t * (3 * (d + 2) * (d + 1) + 1)
        l3, l4 = (float(grid[t, d, q]["std_LER"]) for q in (3, 4))
        pred = l3 * (p / 30) ** (math.log(l4 / l3) / math.log(4 / 3))
        assert ps[0] == std[0] == 25000 * math.ceil(1600 / pred / 25000)
        z = 1.96 * math.sqrt(s + w)
        red, lo, hi = 1 - u / v, 1 - u / v * math.exp(z), 1 - u / v * math.exp(-z)
        assert all(
            abs(a - b) < 1e-10 for a, b in zip((u, v, red, lo, hi), r.pop("ref"))
        ), key
        rows[key] = dict(
            r, ps=ps, std=std, n=ps[0], ps_LER=u, std_LER=v, red=red, low=lo, high=hi
        )
    assert set(rows) == {(t, d, p) for t in TIMES for d in (5, 7) for p in RATES} | {
        (t, 9, p) for t in SPARSE for p in RATES
    }
    assert sum(v["n"] for v in rows.values()) == 8631875000
    steps = [(t, d, p) for t, d, p in rows if d > 5]
    assert len(steps) == 32
    for t, d, p in steps:
        lower, upper = rows[t, d - 2, p], rows[t, d, p]
        assert upper["red"] > lower["red"] and d * upper["v"] > (d - 2) * lower["v"], (
            t,
            d,
            p,
        )
    print("Verified increases in both R and d*v in all 32 matched comparisons")
    assert all(
        rows[t, 5, 20]["high"] < 0 and rows[t, 5, 20]["saturated"] for t in TIMES
    )
    assert all(
        rows[t, 5, p]["high"] < 0 < rows[t, 9, p]["low"] for t in SPARSE for p in RATES
    )
    for p, expected in [(20, (4, 6, 3)), (25, (11, 0, 2))]:
        wins = sum(rows[t, 7, p]["low"] > 0 for t in TIMES)
        losses = sum(rows[t, 7, p]["high"] < 0 for t in TIMES)
        assert (wins, losses, len(TIMES) - wins - losses) == expected
    check_crossovers(rows, grid)
    return rows


def figure(rows):
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.93))
    top = max(47, math.ceil(100 * max(r["high"] for r in rows.values())) + 5)
    assert min(r["low"] for r in rows.values()) > -0.84
    fig.subplots_adjust(left=0.082, right=0.987, bottom=0.18, top=0.77, wspace=0.32)
    labels = [
        Line2D(
            [],
            [],
            lw=1.3 if d != 9 else 0,
            marker=m,
            ms=4.7,
            color=c,
            label=r"$%d\rightarrow%d$" % (d, d + 2),
        )
        for d, c, m in series
    ]
    fig.legend(
        handles=labels,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.994),
        ncol=3,
        framealpha=0.91,
        borderaxespad=0,
        handlelength=2.2,
        handletextpad=0.56,
        columnspacing=1.6,
        fontsize=8,
    )
    for i, (ax, p) in enumerate(zip(axes, (20, 25, 20))):
        setup(ax, "abc"[i], rf"$p=0.{p}\%$", False)
        ax.set_xlim(3.55, 16.45)
        ax.set_xticks(range(4, 17, 2))
        ax.set_xticks(range(5, 16, 2), minor=True)
        if i < 2:
            ax.set_ylim(-84, top)
            ax.set_yticks(range(-80, top + 1, 20))
            ax.axhline(0, color=ink, lw=0.92, ls=":")
        else:
            ax.set_ylim(64, 103)
            ax.set_yticks(range(65, 101, 5))
            ax.axhline(100, color=ink, lw=0.92, ls=(0, (3, 2)))
        for d, c, m in series:
            pts = [(t, rows[t, d, p]) for t in TIMES if (t, d, p) in rows]
            if d < 9 and i < 2:
                reduction(ax, pts, c, m)
            elif i < 2:
                for t, r in pts:
                    ax.errorbar(
                        t,
                        100 * r["red"],
                        yerr=[
                            [100 * (r["red"] - r["low"])],
                            [100 * (r["high"] - r["red"])],
                        ],
                        fmt=m,
                        ms=4.6,
                        color=c,
                        mec="white",
                        mew=0.48,
                        elinewidth=1,
                        capsize=2.5,
                        zorder=5,
                    )
            elif d < 9:
                ax.plot(
                    [t for t, r in pts],
                    [100 * r["mean"] / r["B"] for t, r in pts],
                    marker=m,
                    ms=4.25,
                    mew=0.33,
                    mec="white",
                    lw=1.04,
                    color=c,
                )
            else:
                for t, r in pts:
                    ax.plot(
                        t,
                        100 * r["mean"] / r["B"],
                        marker=m,
                        ms=6.3 if t == 8 else 4.8,
                        mfc="none" if t == 8 else c,
                        mec=c,
                        mew=0.85,
                        zorder=5,
                    )
    axes[0].set_ylabel("LER reduction (%)", labelpad=2)
    axes[2].set_ylabel("Mean preparations (%)", labelpad=3)
    fig.text(0.53, 0.038, r"Number of layers $T$", ha="center", fontsize=9.4)
    savefig(fig, "low_noise")


def table_rows(rows):
    result = []
    for p in RATES:
        for t in TIMES:
            if t > 4:
                result.append(r"\addlinespace[3pt]")
            for d in (5, 7, 9):
                if (t, d, p) not in rows:
                    continue
                r = rows[t, d, p]
                mark = "*" if r["saturated"] else r"\phantom{*}"
                draws = f"{r['n'] / 1e6:,.3f}".rstrip("0").rstrip(".")
                result.append(
                    " & ".join(
                        [
                            str(t),
                            r"$%d\to %d$" % (d, d + 2),
                            str(r["checks"]) + mark,
                            draws,
                            f"{r['mean']:,.1f}/{r['B']:,}",
                            f"{100 * r['mean'] / r['B']:.1f}",
                            f"{r['peak']}/{r['cap']}",
                            f"{r['ps_LER'] * 1e6:.3f}",
                            f"{r['std_LER'] * 1e6:.3f}",
                            "$"
                            + rf"{100 * r['red']:.1f}\,[{100 * r['low']:.1f},{100 * r['high']:.1f}]"
                            + "$",
                        ]
                    )
                    + r"\\"
                )
    return result
