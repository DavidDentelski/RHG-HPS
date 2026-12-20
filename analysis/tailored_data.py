"""Derive the appendix and supplementary tables from the six confirmation records."""

import json, math
from gate_plots import HERE, flow, labels, ci


def calculate(rows, plot=False):
    root = HERE / "clifford_six_confirmation"
    from gate_data import h_reports, report

    earlier = report(
        "clifford_six_confirmation",
        "61c9840bccbbbc9947b60b398f1d20895e43b414fc428cad1f42c046548c07b3",
    )
    grid, _ = h_reports()
    # The six cases were specified before the common boundary convention.
    data = {"S_d5_p3_T5": earlier["S_d5_p3_T5"]}
    for key, z in grid["followup"].items():
        assert z["resource_pass"] and z["n"] == earlier[key]["n"]
        data[key] = dict(
            z,
            product="X-Z",
            protocol="endpoint" if key[-1] == "5" else "fixed",
            hist_OBC=z["hist"],
            preparations=z["costs"],
        )
    assert sum(r["n"] for r in data.values()) == 867175000
    plan = json.loads((root / "plan.json").read_bytes())
    assert not plan["test"]
    assert len(data) == 6 and data.keys() == plan["shots"].keys()
    cases = {
        key: rows[int(key[-1]), 3, key[0], int(key[3]), z["protocol"], z["product"]]
        for key, z in data.items()
    }
    assert all(k == r["cell"] for k, r in cases.items())
    if plot:
        panel(cases, data)
    primary = []
    counts = []
    costs = []
    for key in sorted(data, key=lambda k: (k[-1], k[0], k)):
        r = cases[key]
        z = data[key]
        n = z["n"]
        assert n == plan["shots"][key]
        assert r["policy"] == z["protocol"] and z["product"] == r["test"]
        hist = z["hist_OBC"]
        assert sum(hist) == n

        def hit(mask):
            return sum(v for i, v in enumerate(hist) if i & mask == mask)

        fail = z["failures"]
        assert [hit(j) for j in (1, 2, 4)] == [fail[j] for j in "OBC"]
        x = fail["C"]

        def estimate(arm):
            y = fail[arm]
            v = (
                (
                    (1 / x + 1 / y - 2 / n)
                    if arm == "A"
                    else (x + y - 2 * hit(5 if arm == "O" else 6)) / (x * y)
                )
                * n
                / (n - 1)
            )
            w = 1.959963984540054 * math.sqrt(v)
            a = z["C_vs"][arm]
            for name, t in [("reduction", 0), ("lo95", w), ("hi95", -w)]:
                assert abs(a[name] - 100 * (1 - x / y * math.exp(t))) < 1e-8
            return ci(dict(a, reduction_pct=a["reduction"]))

        def line(*fields):
            return " & ".join(map(str, fields)) + r"\\"

        keycols = [r["gate"], r["T"], labels(r["d"])]
        primary.append(
            line(
                r["gate"],
                flow(r["test"]),
                r["T"],
                labels(r["d"]),
                *[estimate(j) for j in "AOB"],
            )
        )
        counts.append(
            line(
                *keycols, "%.3f" % (n / 1e6), *[fail[j] for j in "AOBC"], hit(5), hit(6)
            )
        )
        pre = z["preparations"]
        assert pre["A"] == dict(mean=r["budget"], peak=r["peak_limit"])
        assert all(
            pre[i]["upper95"] < r["budget"] and pre[i]["peak"] <= r["peak_limit"]
            for i in "OBC"
        )
        costs.append(
            line(
                *keycols,
                *["%.2f" % pre[i]["mean"] for i in "OBC"],
                r["budget"],
                "/".join("%.2f" % pre[i]["upper95"] for i in "OBC"),
                "/".join(str(pre[i]["peak"]) for i in "OBCA"),
            )
        )
    return counts + primary + costs


def panel(info, data):
    from plots import plt, series, savefig
    from matplotlib.lines import Line2D

    keys = sorted(data, key=lambda k: (k[-1], k[0], k))
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.70), sharey=True)
    fig.subplots_adjust(left=0.214, right=0.983, bottom=0.19, top=0.78, wspace=0.115)
    y = [0, 1, 2, 3.32, 4.65, 5.65]
    for i, (ax, arm, title) in enumerate(
        zip(axes, "OBC", ["Original HPS", "Matched HPS", "Targeted HPS"])
    ):
        ax.set_title(
            "(" + chr(97 + i) + ")  " + title + " $" + arm + "$", fontsize=8.4, pad=5
        )
        ax.set_xlim(-48, 23)
        ax.set_xticks([-40, -20, 0, 20])
        ax.set_ylim(6.23, -0.58)
        ax.set_axisbelow(True)
        ax.axvspan(-48, 0, facecolor="#f7f0ef", zorder=0)
        ax.axvline(0, color="#525861", lw=0.82, zorder=1)
        ax.grid(axis="x", lw=0.49, color="#c8cdd3", ls="--")
        ax.set_yticks(y, [labels(info[k]["d"]) for k in keys])
        ax.tick_params(axis="y", length=0, pad=5, labelsize=8.1)
        ax.tick_params(axis="x", length=2.5, pad=2, width=0.6)
        for loc in (2.66, 3.985):
            ax.axhline(loc, color="#959ca6", lw=0.55)
        for pos, k in zip(y, keys):
            r = data[k]
            d, col, mark = next(s for s in series if s[0] == info[k]["d"])
            m, n = r["failures"][arm], r["failures"]["A"]
            total = r["n"]
            w = 1.95996398454 * math.sqrt(
                (1 / m + 1 / n - 2 / total) * total / (total - 1)
            )
            lo, x, hi = [100 * (1 - m / n * math.exp(t)) for t in [w, 0, -w]]
            assert -48 < lo < x < hi < 23
            if arm == "C":
                assert abs(lo - r["C_vs"]["A"]["lo95"]) < 1e-8
            ax.errorbar(
                [x],
                [pos],
                xerr=[[x - lo], [hi - x]],
                fmt=mark,
                color=col,
                ms=4.6,
                mec="white",
                mew=0.48,
                elinewidth=1.05,
                capsize=2.3,
            )
    for name, pos in [
        (r"$H,\ T{=}5$", 1),
        (r"$S,\ T{=}5$", 3.32),
        (r"$H,\ T{=}9$", 5.65),
    ]:
        axes[0].text(
            -0.834,
            pos,
            name,
            ha="left",
            va="center",
            fontsize=8.5,
            transform=axes[0].get_yaxis_transform(),
        )
    fig.text(0.013, 0.935, r"$p=0.3\%$", fontsize=9.4, va="center")
    handles = [
        Line2D([], [], marker=m, ls="none", ms=4.7, color=c, label=labels(d))
        for d, c, m in series
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.59, 1.012),
        ncol=3,
        frameon=False,
        handlelength=0.8,
        columnspacing=2,
        fontsize=8.5,
    )
    fig.text(
        0.595,
        0.028,
        "Reduction in logical error rate relative to the larger code (%)",
        ha="center",
        fontsize=8.6,
    )
    savefig(fig, "tailored")
