"""Publication plots using the distance colours and line conventions of GNN v1."""

from figures import plt, np, ink
from output import DATA as HERE  # noqa: F401 - shared evidence root
from output import savefig
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator, NullFormatter
import math

# Match the June 2026 manuscript. The distances refer to the smaller codes.
plt.rcParams.update(plt.rcParamsDefault)
plt.switch_backend("Agg")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.65,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.3,
        "axes.titlesize": 9.1,
    }
)
orange, blue, green = "#ff7f0e", "#1f77b4", "#2ca02c"
series = [(5, orange, "o"), (7, blue, "s"), (9, green, "^")]


def setup(ax, tag, title, rate=True):
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", which="major", width=0.6, length=2.6, pad=2)
    ax.tick_params(which="minor", length=1.6, width=0.44)
    ax.grid(True, which="both", linestyle="--", linewidth=0.49, alpha=0.46)
    ax.set_title("(" + tag + ")  " + title, pad=5)
    if rate:
        ax.set_xscale("log")
        ax.set_xlim(0.00284, 0.00528)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks([0.003, 0.004, 0.005], ["0.3", "0.4", "0.5"])


def legend(fig, arms=(), y=0.994):
    items = [
        Line2D(
            [],
            [],
            lw=1.4,
            marker=m if not arms else None,
            ms=4.2,
            color=c,
            label=r"$%d\rightarrow%d$" % (d, d + 2),
        )
        for d, c, m in series
    ]
    for i, s in enumerate(arms):
        items.append(
            Line2D(
                [],
                [],
                ls="--" if i else "-",
                lw=1.05,
                color="#272727",
                marker="o" if i else "s",
                ms=4.05,
                label=s,
            )
        )
    fig.legend(
        handles=items,
        loc="upper center",
        bbox_to_anchor=(0.525, y),
        frameon=True,
        fancybox=True,
        framealpha=0.91,
        ncol=len(items),
        borderaxespad=0,
        handlelength=2.2,
        handletextpad=0.56,
        columnspacing=1.6,
        fontsize=8,
    )


def trace(ax, x, y, col, mark, ci, dashed=False):
    # No offset or smoothing. Bands connect measured pointwise endpoints.
    lo, hi = np.array(ci).T
    ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
    if len(x) == 1:
        ax.vlines(x, lo, hi, lw=1.1, color=col)
        ax.plot(
            [x[0]] * 2,
            [lo[0], hi[0]],
            ls="none",
            marker="_",
            ms=4.6,
            mew=0.8,
            color=col,
        )
    ax.plot(
        x,
        y,
        marker=mark,
        ms=4.25 if mark == "s" else 4.25,
        ls="--" if dashed else "-",
        linewidth=1.04,
        mew=0.33,
        mec="white",
        color=col,
    )


def reduction(ax, pts, col, mark, dashed=False):
    if pts:
        trace(
            ax,
            [u for u, r in pts],
            [100 * r["red"] for u, r in pts],
            col,
            mark,
            [(100 * r["low"], 100 * r["high"]) for u, r in pts],
            dashed,
        )


def ler_band(row, arm):
    n, x, z, b = row[arm]
    mu = row[arm + "_LER"]
    w = 1.96 * math.sqrt(((x + z + 2 * b) / 4 - n * mu**2) / (n * (n - 1))) / mu
    return mu * math.exp(-w), mu * math.exp(w)


def overview(rows):
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.93))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.185, top=0.77, wspace=0.30)
    legend(fig, ("Standard $d+2$", "Post-selected $d$"))
    for ax, t, tag in zip(axes, (4, 6, 8), "abc"):
        setup(ax, tag, rf"$T={t}$")
        ax.set_yscale("log")
        ax.set_ylim(7e-7, 1.25e-2)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=[1], numticks=7))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=[2, 4, 6, 8], numticks=10))
        ax.yaxis.set_minor_formatter(NullFormatter())
        for d, c, _ in series:
            pts = [(p / 1000, rows[t, d, p]) for p in (3, 4, 5)]
            for arm, mark in [("std", "s"), ("ps", "o")]:
                trace(
                    ax,
                    [x for x, r in pts],
                    [r[arm + "_LER"] for x, r in pts],
                    c,
                    mark,
                    [ler_band(r, arm) for x, r in pts],
                    arm == "ps",
                )
    axes[0].set_ylabel("Logical error rate", labelpad=2)
    fig.text(0.54, 0.038, "Physical error rate $p$ (%)", ha="center", fontsize=9.4)
    savefig(fig, "comparison")


def depths(rows):
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.93))
    fig.subplots_adjust(left=0.085, right=0.988, bottom=0.185, top=0.77, wspace=0.18)
    legend(fig)
    low = 10 * math.floor(min(0, min(10 * v["low"] for v in rows.values())))
    high = 10 * math.ceil(max(10 * v["high"] for v in rows.values()))
    for ax, p, tag in zip(axes, (3, 4, 5), "abc"):
        setup(ax, tag, f"$p=0.{p}" + r"\%$", False)
        ax.set_xticks(range(4, 17, 2))
        ax.set_xticks(range(5, 16, 2), minor=True)
        ax.set_xlim(3.6, 16.4)
        ax.set_ylim(low - 3, high + 2)
        ax.set_yticks(range(low, high + 1, 10 if high - low <= 90 else 20))
        ax.axhline(0, color=ink, lw=0.92, ls=":")
        for d, c, m in series:
            reduction(ax, [(t, rows[t, d, p]) for t in range(4, 17)], c, m)
    axes[0].set_ylabel("LER reduction (%)", labelpad=2)
    fig.text(0.54, 0.038, r"Number of layers $T$", ha="center", fontsize=9.4)
    savefig(fig, "depths")


def usage(rows, only=None):
    """Both figures use exactly the schedules in the LER comparison."""
    x = np.arange(4, 17)
    for name, num, den, label, limits, ticks in [
        ("usage", "peak", "cap", "Peak live qubits (%)", (57, 104), range(60, 101, 10)),
        (
            "preparations",
            "mean",
            "B",
            "Mean preparations (%)",
            (79, 102),
            range(80, 101, 5),
        ),
    ]:
        if only and name != only:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.93))
        fig.subplots_adjust(
            left=0.085, right=0.988, bottom=0.185, top=0.77, wspace=0.18
        )
        legend(fig)
        for ax, p, tag in zip(axes, (3, 4, 5), "abc"):
            setup(ax, tag, f"$p=0.{p}" + r"\%$", False)
            ax.set_xlim(3.6, 16.4)
            ax.set_xticks(range(4, 17, 2))
            ax.set_xticks(range(5, 16, 2), minor=True)
            ax.axhline(100, color=ink, lw=0.92, ls=(0, (3, 2)))
            ax.set_ylim(*limits)
            ax.set_yticks(ticks)
            for i, (d, c, mark) in enumerate(series):
                keys = [(int(t), d, p) for t in x]
                y = np.array([100 * rows[k][num] / rows[k][den] for k in keys])
                assert len(y) == 13 and max(y) <= 100
                ax.plot(x, y, color=c, lw=1.14, zorder=2 + i * 0.1)
                # When the resource ratios coincide, use nested outlines at
                # the measured coordinates. No jitter or fitted interpolation.
                near = np.array(
                    [
                        any(
                            abs(100 * rows[t, v, p][num] / rows[t, v, p][den] - val)
                            < 1.1
                            for v, _, _ in series
                            if v != d
                        )
                        for t, val in zip(x, y)
                    ]
                )
                ax.plot(
                    x[near],
                    y[near],
                    ls="none",
                    marker=mark,
                    ms=[5.35, 3.25, 2.65][i],
                    mfc="none" if i < 2 else c,
                    mec=c,
                    mew=0.78,
                    zorder=4 + i * 0.1,
                )
                ax.plot(
                    x[~near],
                    y[~near],
                    ls="none",
                    marker=mark,
                    ms=4.5,
                    color=c,
                    mec="white",
                    mew=0.36,
                    zorder=5,
                )
        axes[0].set_ylabel(label, labelpad=2)
        fig.text(0.54, 0.038, r"Number of layers $T$", ha="center", fontsize=9.4)
        savefig(fig, name)
