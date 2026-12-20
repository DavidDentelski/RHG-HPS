"""Plots and numerical appendices for the Clifford snapshot."""

import csv
from matplotlib.lines import Line2D
from plots import HERE, plt, np, series, ink, savefig

GATES = {"H": "Hadamard", "S": "Phase", "CX": "CNOT"}
TESTS = {
    "H": ["X-Z", "Z-X"],
    "S": ["X-Y", "Z-Z", "Y-negX"],
    "CX": ["YZ-XY", "XI-XX", "IZ-ZZ", "ZI-ZI", "IX-IX"],
}
POLICY = {"main": "Full", "fixed": "Fixed", "endpoint": "End"}


def flow(test):
    a, b = test.split("-")
    return "$" + a + r"\,\to\," + b.replace("neg", "-") + "$"


def data():
    out = {}
    with (HERE / "gate_measurements.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            assert r["phase"] == "confirm" and r["planned_draws_reached"] == "True"
            for k in (
                "T",
                "d",
                "ps_draws",
                "std_draws",
                "ps_flips",
                "std_flips",
                "peak",
                "peak_limit",
                "budget",
            ):
                r[k] = int(r[k])
            for k in (
                "reduction_pct",
                "lo95",
                "hi95",
                "mean_preps",
                "upper95_preps",
                "ps_rate",
                "std_rate",
            ):
                r[k] = float(r[k]) if r[k] else None
            key = (
                r["T"],
                round(float(r["p"]) * 1000),
                r["gate"],
                r["d"],
                r["policy"],
                r["test"],
            )
            assert key not in out
            out[key] = r
    for t, p, g, d in {k[:4] for k in out}:
        policies = ["main", "fixed"] if t == 9 else ["endpoint"]
        for test in TESTS[g] + ["generators"]:
            refs = [out[t, p, g, d, a, test] for a in policies]
            assert (
                len({(r["std_draws"], r["std_flips"], r["std_rate"]) for r in refs})
                == 1
            )
    import math

    for key, r in out.items():
        if key[-1] == "generators":
            names = TESTS[key[2]]
            for arm in ("std", "ps"):
                rates = [
                    out[key[:-1] + (z,)][arm + "_rate"]
                    for z in names
                    if not z.startswith("Y")
                ]
                assert math.isclose(sum(rates) / len(rates), r[arm + "_rate"])
        else:
            m, n = r["ps_draws"], r["std_draws"]
            a, b = r["ps_flips"], r["std_flips"]
            assert math.isclose(a / m, r["ps_rate"]) and math.isclose(
                b / n, r["std_rate"]
            )
            w = (1.959963984540054 if key[2] == "H" else 1.96) * math.sqrt(
                (m / a - 1) / (m - 1) + (n / b - 1) / (n - 1)
            )
            for field, t in [("lo95", w), ("hi95", -w)]:
                assert (
                    abs(100 * (1 - (a / m) / (b / n) * math.exp(t)) - r[field]) < 1e-7
                )
        assert abs(100 * (1 - r["ps_rate"] / r["std_rate"]) - r["reduction_pct"]) < 1e-7
        assert r["upper95_preps"] < r["budget"] and r["peak"] <= r["peak_limit"]
    # The older CSV includes a generator-only mean. Replace it with the
    # equally weighted mean over all tested products before plotting.
    import json
    from gate_data import h_reports

    hist = json.loads((HERE / "clifford_histograms.json").read_bytes())
    hist["S_d9_p3_T5"] = json.loads((HERE / "S_d9_p3_T5_histogram.json").read_bytes())
    grid, repeat = h_reports()
    for cell, case in {**grid["main"], **repeat["main"]}.items():
        hist[cell] = {"standard": case["standard"]["hist"]}
        for tag, record in case["policies"].items():
            hist[cell]["fixed" if tag == "fixed" else "ps"] = record["hist"]
    with (HERE / "gate_all_means.csv").open() as f:
        reference = {(r["cell"], r["policy"]): r for r in csv.DictReader(f)}
    for k, r in out.items():
        if k[-1] != "generators":
            continue
        cell, policy = r["cell"], r["policy"]
        products = [out[k[:-1] + (a,)] for a in TESTS[r["gate"]]]

        def moments(arm):
            n = r[arm + "_draws"]
            flips = [v[arm + "_flips"] for v in products]
            total = sum(flips)
            h = hist[cell][
                "standard" if arm == "std" else "fixed" if policy == "fixed" else "ps"
            ]
            assert sum(h) == n
            assert sorted(flips) == sorted(
                sum(count for i, count in enumerate(h) if i & (1 << j))
                for j in range(len(products))
            )
            second = sum(i.bit_count() ** 2 * count for i, count in enumerate(h))
            if cell == "S_d9_p3_T5":
                # Retain the conservative interval used in the manuscript.
                # The recovered histogram verifies the bound independently.
                assert int(r[arm + "_affected"]) == flips[0] + flips[1] <= flips[2]
                bound = total + 2 * (flips[0] + flips[1])
                assert second <= bound
                second = bound
            return total / (n * len(products)), (n * second / total**2 - 1) / (n - 1)

        x, s = moments("ps")
        y, w = moments("std")
        width = (1.959963984540054 if r["gate"] == "H" else 1.96) * math.sqrt(s + w)
        r.update(
            ps_rate=x,
            std_rate=y,
            reduction_pct=100 * (1 - x / y),
            lo95=100 * (1 - x / y * math.exp(width)),
            hi95=100 * (1 - x / y * math.exp(-width)),
        )
        for field in ("ps_rate", "std_rate", "reduction_pct", "lo95", "hi95"):
            target = float(reference[cell, policy][field])
            assert abs(r[field] - target) < 1e-7, (cell, field, target, r[field])
    return out


def labels(d):
    return r"$%d\rightarrow%d$" % (d, d + 2)


def products(rows, p):
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.72), sharey=True)
    fig.subplots_adjust(left=0.184, right=0.987, bottom=0.137, top=0.842, wspace=0.108)
    y = np.array([0, 1, 2.48, 3.48, 4.48, 5.96, 6.96, 7.96, 8.96, 9.96])
    names = [(g, test) for g in GATES for test in TESTS[g]]
    for j, policy in enumerate(("endpoint", "main", "fixed")):
        ax = axes[j]
        ax.set_axisbelow(True)
        ax.set_title(
            (
                r"(a)  $T=5$, endpoint",
                r"(b)  $T=9$, full budget",
                r"(c)  $T=9$, fixed first",
            )[j],
            pad=5,
            fontsize=8.4,
        )
        left, right = (-46, 100) if j == 0 else (-13, 73)
        ax.axvspan(left, 0, facecolor="#f7f0ef", zorder=0)
        ax.axvline(0, color="#525861", lw=0.82, zorder=1)
        ax.grid(axis="x", lw=0.49, color="#c8cdd3", ls="--")
        ax.set_ylim(10.52, -0.58)
        ax.set_yticks(y, [flow(test) for g, test in names])
        ax.tick_params(axis="y", length=0, pad=5, labelsize=8.2)
        ax.tick_params(axis="x", length=2.5, pad=2, width=0.6)
        for loc in (1.74, 5.22):
            ax.axhline(loc, color="#959ca6", lw=0.55)
        for i, (d, c, m) in enumerate(series):
            points = [
                rows[5 if j == 0 else 9, p, g, d, policy, test] for g, test in names
            ]
            x = np.array([r["reduction_pct"] for r in points])
            lo = np.array([r["lo95"] for r in points])
            hi = np.array([r["hi95"] for r in points])
            assert min(lo) > left and max(hi) < right
            ax.errorbar(
                x,
                y + 0.255 * (i - 1),
                xerr=[x - lo, hi - x],
                fmt=m,
                color=c,
                ms=3.35,
                mec="white",
                mew=0.38,
                capsize=1.55,
                elinewidth=0.96,
            )
        ax.set_xlim(left, right)
        ax.set_xticks([-40, 0, 40, 80] if j == 0 else [0, 20, 40, 60])
    for label, loc in [("H", 0.5), ("S", 3.48), ("CNOT", 7.96)]:
        axes[0].text(
            -0.69,
            loc,
            label,
            transform=axes[0].get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=8.7,
            fontweight="medium",
        )
    handles = [
        Line2D([], [], marker=m, ls="none", ms=4.7, color=c, label=labels(d))
        for d, c, m in series
    ]
    fig.text(0.013, 0.95, r"$p=0.%d\%%$" % p, ha="left", va="center", fontsize=9.4)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.58, 1.008),
        ncol=3,
        frameon=False,
        handlelength=0.8,
        columnspacing=2,
        fontsize=8.5,
    )
    fig.text(
        0.59, 0.019, "Reduction in logical error rate (%)", ha="center", fontsize=9
    )
    savefig(fig, f"gate_products_{p}")


def averages(rows):
    depths = [5, 9]
    rates = sorted({k[1] for k in rows})
    fig, axes = plt.subplots(
        len(depths),
        3,
        figsize=(7.08, 2.84 + 1.84 * (len(depths) - 1)),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    h = fig.get_figheight()
    fig.subplots_adjust(
        left=0.091,
        right=0.982,
        bottom=0.46 / h,
        top=1 - 0.68 / h,
        wspace=0.13,
        hspace=0.36,
    )
    handles = [
        Line2D([], [], color=c, marker=m, lw=1.15, ms=4.1, label=labels(d))
        for d, c, m in series
    ]
    for style, label in [
        ("-", "Full or endpoint" if 5 in depths else "Nine-plane budget"),
        ("--", "Fixed first segment"),
    ]:
        handles.append(Line2D([], [], color=ink, linestyle=style, lw=1.05, label=label))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.004),
        frameon=False,
        ncol=len(handles),
        handlelength=1.85,
        columnspacing=1.45,
        handletextpad=0.46,
        fontsize=7.9,
    )
    for i, t in enumerate(depths):
        for j, g in enumerate(GATES):
            ax = axes[i, j]
            tag = "abcdef"[3 * i + j]
            ax.set_title(f"({tag})  {GATES[g]},  $T={t}$", fontsize=8.8, pad=4)
            ax.grid(axis="y", lw=0.5, ls="--", alpha=0.55)
            ax.set_axisbelow(True)
            ax.set_xticks(rates, [f"0.{p}" for p in rates])
            ax.set_xlim(min(rates) - 0.22, max(rates) + 0.22)
            ax.tick_params(width=0.55, length=2.5, pad=2)
            for d, c, m in series:
                for a in ["main", "fixed"] if t == 9 else ["endpoint"]:
                    pts = [rows.get((t, p, g, d, a, "generators")) for p in rates]
                    if not any(pts):
                        continue

                    def values(field):
                        return [
                            r[field] if r and r[field] is not None else np.nan
                            for r in pts
                        ]

                    y, lo, hi = map(values, ["reduction_pct", "lo95", "hi95"])
                    ax.plot(
                        rates,
                        y,
                        ls="--" if a == "fixed" else "-",
                        marker=m,
                        ms=4.1,
                        mfc="white" if a == "fixed" else c,
                        color=c,
                        lw=1.02,
                        mew=0.75,
                    )
                    ax.fill_between(rates, lo, hi, color=c, lw=0, alpha=0.14)
                    for k in range(len(pts)):
                        if (
                            pts[k]
                            and (k == 0 or not pts[k - 1])
                            and (k + 1 == len(pts) or not pts[k + 1])
                        ):
                            ax.vlines(rates[k], lo[k], hi[k], color=c, lw=0.85)
            if not any(k[0] == t and k[2] == g for k in rows):
                ax.text(
                    0.5,
                    0.5,
                    "Awaiting confirmation",
                    va="center",
                    ha="center",
                    transform=ax.transAxes,
                    color="#65727c",
                )
    fig.text(
        0.015, 0.48, "Mean LER reduction (%)", va="center", rotation=90, fontsize=8.7
    )
    fig.text(0.54, 0.06 / h, "Physical error rate $p$ (%)", ha="center", fontsize=9)
    savefig(fig, "gate_means")


def ci(r):
    if r["lo95"] is None:
        return r"\textit{low count}"
    fmt = (
        r"$%.2f\,[%.2f,%.2f]$"
        if r.get("ps_source") == "independent" and r.get("test") == "generators"
        else r"$%.1f\,[%.1f,%.1f]$"
    )
    return fmt % (r["reduction_pct"], r["lo95"], r["hi95"])


def record(rows):
    cells = {k[:4] for k in rows}
    n = len(cells)
    gen = [r for k, r in rows.items() if k[-1] == "generators"]
    prod = [r for k, r in rows.items() if k[-1] != "generators"]
    flags = {
        (r["cell"], r["policy"])
        for r in rows.values()
        if r["precise"] != "True" or r["cost_pass"] != "True"
    }
    print("Completed comparisons with precision or resource flags:", sorted(flags))
    assert len(gen) == sum(1 + (t == 9) for t, p, g, d in cells)
    count = sum(r["favors"] == "PS" for r in prod)
    opposite = sum(r["favors"] == "standard" for r in prod)
    lower = sum(r["cost_pass"] == "True" for r in gen)
    assert (n, len(gen), len(prod), count, opposite, lower) == (54, 81, 270, 264, 4, 81)
    assert all(r["lo95"] > 0 for r in gen) and not flags
    for rate, counts in [(3, (85, 4, 1)), (4, (89, 0, 1)), (5, (90, 0, 0))]:
        subset = [r for r in prod if round(1000 * float(r["p"])) == rate]
        assert (
            tuple(
                sum(r["favors"] == v for r in subset)
                for v in ("PS", "standard", "inconclusive")
            )
            == counts
        )
    lines = []
    for t, p in sorted({(k[0], k[1]) for k in rows}, reverse=True):
        blocks = [(g, d) for g in GATES for d, _, _ in series if (t, p, g, d) in cells]
        policies = ("main", "fixed") if t == 9 else ("endpoint",)

        def select(g, d, test):
            return [rows[t, p, g, d, a, test] for a in policies]

        def triple(pair, a, b, fmt):
            return "/".join([fmt(r[a]) for r in pair] + [fmt(pair[0][b])])

        for g, d in blocks:
            a = select(g, d, "generators")
            samples = triple(a, "ps_draws", "std_draws", lambda x: f"{x / 1e6:g}")
            cost = triple(a, "mean_preps", "budget", lambda x: f"{x:.0f}")
            upper = "/".join("%.1f" % r["upper95_preps"] for r in a)
            peak = triple(a, "peak", "peak_limit", str)
            values = [
                ci(r) + (r"$^\dagger$" if (r["cell"], r["policy"]) in flags else "")
                for r in a
            ]
            lines.append(
                " & ".join([g, labels(d), samples, cost, upper, peak, *values]) + r"\\"
            )
        for j, (g, d) in enumerate(blocks):
            for i, test in enumerate(TESTS[g]):
                a = select(g, d, test)
                fails = triple(a, "ps_flips", "std_flips", str)
                values = [
                    ci(r)
                    + (
                        r"$^\dagger$"
                        if not (r["precise"] == "True" and r["cost_pass"] == "True")
                        else ""
                    )
                    for r in a
                ]
                lines.append(
                    " & ".join(
                        [
                            g if i == 0 else "",
                            labels(d) if i == 0 else "",
                            flow(test),
                            fails,
                            *values,
                        ]
                    )
                    + r"\\"
                )
    return lines
