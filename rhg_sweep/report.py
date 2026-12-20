"""Paired-basis uncertainty and independent-arm comparisons."""

from collections import Counter, defaultdict
from math import exp, sqrt

from scipy.stats import binomtest

from .jobs import atomic_text, reference, results, save_csv


def se(total, squares, n):
    if n < 2:
        return None
    return sqrt(max(0, (squares - total * total / n) / (n * (n - 1))))


def arm_summary(t, d, p, arm, s, ref, target):
    n = s["n"]
    x, z, b = s["x"], s["z"], s["both"]
    assert 0 <= b <= min(x, z) and x + z - b <= n <= target
    q = s["preps"] / n
    cost_se = se(s["preps"], s["preps2"], n)
    mu = (x + z) / (2 * n)
    mean_se = se((x + z) / 2, (x + z + 2 * b) / 4, n)
    r = {
        "T": t,
        "d": d,
        "p": p,
        "arm": arm,
        "distance": int(ref["distance"]),
        "accepted": n,
        "target": target,
        "complete": (n == target),
        "sections_per_T4": (0 if arm == "std" else 1 if t == 4 else {5: 2, 7: 6, 9: 8}[d]),
        "mean_preparations": q,
        "prep_low95": q - 1.96 * cost_se if cost_se is not None else "",
        "prep_high95": q + 1.96 * cost_se if cost_se is not None else "",
        "max_preparations": s["max_preps"],
        "peak_live": int(ref["peak_live"]),
        "held": int(ref["held"]),
        "both_fail": b,
        "any_fail": x + z - b,
        "mean_LER": mu,
        "mean_se": mean_se if mean_se is not None else "",
    }
    # Bonferroni over the two bases covers the mean even with arbitrary
    # X/Z dependence or no failures. These are pointwise, not sweep-wide.
    lo = hi = 0.0
    for basis, k in [("X", x), ("Z", z)]:
        test = binomtest(k, n)
        ci = test.proportion_ci()
        simultaneous = test.proportion_ci(0.975)
        lo += simultaneous.low / 2
        hi += simultaneous.high / 2
        r.update(
            {
                basis + "_fail": k,
                basis + "_LER": k / n,
                basis + "_low95": ci.low,
                basis + "_high95": ci.high,
            }
        )
    r.update(mean_low95=lo, mean_high95=hi)
    return r


def compare(a, b):
    d, t = a["d"], a["T"]
    assert a["complete"] and b["complete"] and a["p"] == b["p"]
    budget = b["mean_preparations"]
    size = "over" if a["mean_preparations"] > budget else "within"
    status = "uncertain"
    if a["accepted"] >= 2:
        if a["prep_high95"] < budget:
            status = "below"
        if a["prep_low95"] > budget:
            status = "above"
    u, v = a["mean_LER"], b["mean_LER"]
    red = lo = hi = ""
    if min(u, v) > 0:
        ratio = u / v
        red = 1 - ratio
        if min(a["any_fail"], b["any_fail"]) >= 25:
            width = 1.96 * sqrt((a["mean_se"] / u) ** 2 + (b["mean_se"] / v) ** 2)
            lo, hi = 1 - ratio * exp(width), 1 - ratio * exp(-width)
    return {
        "T": t,
        "d": d,
        "ref_d": d + 2,
        "p": a["p"],
        "accepted_per_arm": a["accepted"],
        "ps_LER": u,
        "std_LER": v,
        "LER_reduction": red,
        "reduction_low95": lo,
        "reduction_high95": hi,
        "ps_any_fail": a["any_fail"],
        "std_any_fail": b["any_fail"],
        "ps_preparations": a["mean_preparations"],
        "std_preparations": budget,
        "prep_saving": 1 - a["mean_preparations"] / budget,
        "budget_mean": size,
        "budget_95": status,
        "ps_peak": a["peak_live"],
        "std_peak": b["peak_live"],
        "peak_saving": 1 - a["peak_live"] / b["peak_live"],
        "ps_held": a["held"],
        "std_held": b["held"],
    }


def tables(out, cfg):
    totals = defaultdict(Counter)
    for result in results(out, cfg):
        j = result["job"]
        row = totals[j["T"], j["d"], j["p"], j["arm"]]
        row["n"] += j["n"]
        for key in ("x", "z", "both", "preps", "preps2"):
            row[key] += result[key]
        row["max_preps"] = max(row["max_preps"], result["max_preps"])
    refs = reference()
    rows = {
        k: arm_summary(*k, r, refs[k[0], k[1], k[3]], cfg["shots"])
        for k, r in sorted(totals.items())
    }
    comparisons = []
    for (t, d, p, arm), a in rows.items():
        if arm != "ps":
            continue
        b = rows.get((t, d, p, "std"))
        if b and a["complete"] and b["complete"]:
            comparisons.append(compare(a, b))
    return list(rows.values()), comparisons


def report(out, cfg):
    rows, comparisons = tables(out, cfg)
    total = 2 * len(cfg["layers"]) * len(cfg["distances"]) * len(cfg["rates"])
    complete = sum(r["complete"] for r in rows)
    title = f"{complete} of {total} arms complete"
    atomic_text(out / "status.txt", title + "\n")
    print(title)
    if not rows:
        return
    save_csv(out / "arms.csv", rows)
    if comparisons:
        save_csv(out / "comparisons.csv", comparisons)
    elif (out / "comparisons.csv").exists():
        (out / "comparisons.csv").unlink()
    plot(out, rows, cfg)
    print("Reports in", out.resolve())


def plot(out, rows, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import ticker
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a1b1bd",
            "text.color": "#16293d",
            "xtick.color": "#455565",
            "ytick.color": "#455565",
            "axes.labelcolor": "#283e50",
            "font.size": 10,
            "pdf.fonttype": 42,
        }
    )
    styles = [("std", "#395989", "s", "Standard, d + 2"), ("ps", "#008474", "o", "Resource PS, d")]
    for t in cfg["layers"]:
        n = len(cfg["distances"])
        points = [r for r in rows if r["T"] == t and r["complete"]]
        if not points:
            for ext in ["pdf", "png"]:
                (out / f"T{t}.{ext}").unlink(missing_ok=True)
            continue
        rates = np.array(cfg["rates"]) * 100
        step = np.diff(rates).min() if len(rates) > 1 else max(0.10, rates[0])
        offset = step * 0.038 if len(rates) > 1 else step * 0.035
        fig, axes = plt.subplots(
            1, n, figsize=(max(6.8, 4.5 * n), 4.85), sharey=True, squeeze=False
        )
        fig.subplots_adjust(
            left=0.095 if n > 1 else 0.15, right=0.974, bottom=0.225, top=0.725, wspace=0.14
        )
        count = len(points)
        partial = "   •   INCOMPLETE" if count < 2 * len(rates) * n else ""
        targets = {r["d"]: r["target"] for r in points}
        mixed = len(set(targets.values())) > 1
        sample_label = (
            "N = accepted draws per arm" if mixed else f"{cfg['shots']:,} accepted draws per arm"
        )
        fig.text(0.04, 0.913, f"RHG memory   /   T = {t}", weight="bold", fontsize=16)
        fig.text(
            0.04,
            0.843,
            f"Full depolarizing noise   •   Correlated MWPM   •   {sample_label}{partial}",
            fontsize=9,
        )
        handles = [
            Line2D([], [], color=c, marker=mk, label=name, ls="--" if a == "std" else "-")
            for a, c, mk, name in styles
        ]
        fig.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(0.985, 0.99),
            frameon=False,
            ncol=2 if n > 1 else 1,
            fontsize=9,
        )
        has_zero = False
        for ax, d in zip(axes[0], cfg["distances"]):
            label = f"d = {d}  vs  {d + 2}"
            if mixed and d in targets:
                label += f"   (N = {targets[d]:,})"
            ax.set_title(label, fontsize=12, weight="bold", pad=10)
            ax.set_yscale("log")
            ax.grid(axis="y", color="#d9e2eb", lw=0.7)
            ax.set_axisbelow(True)
            for arm, c, mk, _ in styles:
                sub = {r["p"]: r for r in points if r["d"] == d and r["arm"] == arm}
                xs = rates + (-offset if arm == "std" else offset)
                ys = [
                    sub[p]["mean_LER"] if p in sub and sub[p]["mean_LER"] else np.nan
                    for p in cfg["rates"]
                ]
                ax.plot(xs, ys, color=c, lw=1.8, ls="--" if arm == "std" else "-", marker=mk, ms=5)
                for x, p in zip(xs, cfg["rates"]):
                    if p not in sub:
                        continue
                    r = sub[p]
                    mu = r["mean_LER"]
                    if mu == 0:
                        has_zero = True
                        ax.plot(x, r["mean_high95"], marker="v", mfc="white", mec=c, mew=1.5, ms=7)
                    else:
                        ax.errorbar(
                            x,
                            mu,
                            yerr=[[max(0, mu - r["mean_low95"])], [max(0, r["mean_high95"] - mu)]],
                            fmt="none",
                            ecolor=c,
                            alpha=0.72,
                            capsize=3,
                            lw=1,
                        )
            ax.set_xlim(rates[0] - 0.25 * step, rates[-1] + 0.25 * step)
            if len(rates) <= 7:
                ax.set_xticks(rates, [f"{p:g}" for p in rates])
            else:
                ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
            ax.set_xlabel("Physical error rate (%)", labelpad=7)
        axes[0, 0].set_ylabel("Mean of X and Z logical error rates", labelpad=9)
        fig.text(
            0.04,
            0.043,
            "Pointwise 95% intervals. Markers offset for visibility."
            + ("  Open triangles mark upper bounds for zero failures." if has_zero else ""),
            fontsize=8,
            color="#455565",
            wrap=True,
        )
        for ext in ["pdf", "png"]:
            fig.savefig(out / f"T{t}.{ext}", dpi=185, bbox_inches="tight")
        plt.close(fig)
