"""Shared paper style. Quantities are reconstructed from random-circuit reports and Tsim batches."""

from algorithm_data import G, C, X, n
from plots import series, ink, plt, savefig, setup
from matplotlib.lines import Line2D


def figure(random):
    nr, nc = (2, 3) if random else (1, 2)
    height = 4.96 if random else 2.98
    fig, axes = plt.subplots(
        nr, nc, figsize=(7.08, height), squeeze=False, sharey=True, sharex=True
    )
    fig.subplots_adjust(
        left=0.091,
        right=0.98,
        top=1 - 0.70 / height,
        bottom=0.46 / height,
        wspace=0.115,
        hspace=0.34,
    )
    keys = [
        Line2D(
            [],
            [],
            color=c,
            marker=m,
            lw=1.15,
            ms=4.1,
            label=r"$%d\rightarrow%d$" % (d, d + 2),
        )
        for d, c, m in series
    ]
    for ls, lab in [("--", "Ordinary HPS"), ("-", "Observable-aware HPS")]:
        keys.append(
            Line2D(
                [],
                [],
                ls=ls,
                color=ink,
                marker="o",
                ms=3.7,
                mfc="white" if ls == "--" else ink,
                lw=1.1,
                label=lab,
            )
        )
    fig.legend(
        handles=keys,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.004),
        ncol=5,
        frameon=False,
        handlelength=2.05,
        columnspacing=1.4,
        handletextpad=0.45,
        fontsize=7.9,
    )
    for i, ax in enumerate(axes.flat):
        if random:
            family = ("target", "joint")[i // 3]
            title = ("Target", "Joint")[i // 3] + r",  $p=0.%d\%%$" % (3 + i % 3)
            x = [4, 8, 12, 16]
            groups = lambda d: [(family, 3 + i % 3, d, L) for L in x]
            ax.set_xticks(x)
            ax.set_xlim(3.1, 16.9)
        else:
            family = ("inject", "teleport")[i]
            title = (r"Direct $T$ injection", r"$T$-state teleportation")[i]
            x = [3, 4, 5]
            groups = lambda d: [(family, p, d, 0) for p in x]
            ax.set_xticks(x, ["0.3", "0.4", "0.5"])
            ax.set_xlim(2.84, 5.16)
        setup(ax, "abcdef"[i], title, False)
        ax.set_yticks(
            range(30 if random else 40, 86 if random else 73, 10 if random else 5)
        )
        ax.set_ylim((28, 85) if random else (38, 72))
        for d, c, m in series:
            for key in ("BA", "CA"):
                y, lo, hi = zip(*(G[g][key][:3] for g in groups(d)))
                assert min(lo) > ax.get_ylim()[0] and max(hi) < ax.get_ylim()[1]
                filled = key == "CA"
                ax.fill_between(
                    x, lo, hi, lw=0, color=c, alpha=0.135 if random else 0.095
                )
                ax.plot(
                    x,
                    y,
                    color=c,
                    ls="-" if filled else "--",
                    lw=1.1,
                    marker=m,
                    ms=(4.05 if random else 3.25)
                    if filled
                    else (4.55 if random else 5.45),
                    mfc=c if filled else "white",
                    mew=0.82,
                    zorder=4 if filled else 3,
                )
    fig.text(0.017, 0.47, "LER reduction (%)", va="center", rotation=90, fontsize=8.7)
    fig.text(
        0.54,
        0.057 / height,
        r"Logical layers $L$" if random else r"Physical error rate $p$ (%)",
        ha="center",
        fontsize=9,
    )
    savefig(fig, "algorithm_random" if random else "algorithm_magic")


def interval(q):
    return r"$%.1f\,[%.1f,%.1f]$" % tuple(q[:3])


def groups(p):
    for t in ("target", "joint", "inject", "teleport"):
        for d in (5, 7, 9):
            for L in (4, 8, 12, 16) if t in ("target", "joint") else (0,):
                yield t, p, d, L


def label(g):
    t, p, d, L = g
    name = {
        "target": "Target",
        "joint": "Joint",
        "inject": "Injection",
        "teleport": "Teleport.",
    }[t]
    return [name, r"$%d\to%d$" % (d, d + 2), str(L) if L else "--"]


def resource(g):
    u = "union" if g[0] == "joint" else "C"
    keys = [k for k, a in X[g] if a == "A"]

    def vals(a):
        sizes = {n[k, a] for k in keys}
        assert len(sizes) == 1
        return str(sizes.pop())

    assert vals("B") == vals(u)

    def maxval(a, j):
        return "%.2f" % max(C[k, a][j] for k in keys)

    failures = [str(sum(X[g][k, a] for k in keys)) for a in ("A", "B", u)]
    return (
        [vals("A"), vals("B")]
        + failures
        + [maxval(a, j) for j in [0, 1] for a in ("B", u)]
    )


def table_rows():
    for p in (3, 4, 5):
        for g in groups(p):
            q = G[g]
            yield (
                label(g)
                + ["%.4f" % (x * 100) for x in (q["BA"][7], q["BA"][6], q["CA"][6])]
                + [interval(q[x]) for x in ("BA", "CA", "CB")]
            )
        for g in groups(p):
            yield label(g) + resource(g)
    for p in (3, 4, 5):
        for d in (5, 7, 9):
            for L in (4, 8, 12, 16):
                t, j = (G[k, p, d, L] for k in ("target", "joint"))
                yield (
                    [r"$0.%d\%%$" % p, r"$%d\to%d$" % (d, d + 2), str(L)]
                    + [" / ".join(map(str, r["CB"][3:6])) for r in (t, j)]
                    + [interval(j["Csingle"])]
                )
