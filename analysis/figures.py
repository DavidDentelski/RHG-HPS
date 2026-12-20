from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rhg_sweep.model import grid, nbr, kind
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np  # noqa: F401 - shared plotting namespace
from matplotlib.patches import Ellipse, Polygon, FancyArrowPatch

ink = "#19191c"
green = "#05863d"
blue = "#1752c7"
red = "#d42c30"
gray = "#64676c"
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.size": 9,
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "text.color": ink,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "axes.unicode_minus": True,
    }
)


def page(w, h):
    global fig, ax
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(0, h), aspect="equal")
    ax.axis("off")


def save(name):
    from output import savefig

    savefig(fig, name)


def label(x, y, s, c=ink, size=10, ha="center", **kw):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=c, zorder=45, **kw)


def line(a, b, c=gray, lw=0.65, z=2, **kw):
    ax.plot(*zip(a, b), color=c, lw=lw, zorder=z, solid_capstyle="round", **kw)


def site(p, c, r=3, open_=False, z=8, ratio=0.73):
    ax.add_patch(
        Ellipse(
            p,
            2 * r,
            2 * r * ratio,
            fc="white" if open_ else c,
            ec=c if open_ else "white",
            lw=0.85 if open_ else 0.31,
            zorder=z,
        )
    )


def arrow(a, b, c=ink, ms=7, lw=0.7, z=10, **kw):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            color=c,
            zorder=z,
            **kw,
        )
    )


def poly(P, c, ec="none", lw=0.4, z=1, alpha=1, **kw):
    ax.add_patch(Polygon(P, fc=c, ec=ec, lw=lw, zorder=z, alpha=alpha, **kw))


def colour(q):
    return blue if kind(q) == 1 else red


def axes(x, y, s=1):
    for dx, dy, letter in [(-10, 10, "x"), (19, 2.7, "y"), (0, 20, "t")]:
        arrow((x, y), (x + dx * s, y + dy * s), ink, 5, 0.57)
        label(x + dx * s * 1.28, y + dy * s * 1.28, "$" + letter + "$", size=9)


def blocks():
    Q, C = grid(13, range(4))

    def unit(h):
        S = {q for q in Q if 5 <= q[0] < 9 and 8 <= q[1] < 8 + h}
        E = [(q, r) for q in S for r in S & nbr(q) if r > q]
        D = {q for q in S if nbr(q) <= S}
        K = {q for q in C if nbr(q) <= D}
        return S, E, D, K

    A, B = unit(4), unit(8)
    joins = [(q, r) for q, r in B[1] if q[1] // 4 != r[1] // 4]
    assert tuple(map(len, A)) == (48, 72, 12, 2)
    assert tuple(map(len, B)) == (96, 152, 32, 6) and len(joins) == 8
    return A, B, joins


def lattice(S, E, f, r, joins=(), fade=False):
    for y in sorted(set(q[1] // 4 for q in S)):
        for t in range(4):
            corners = [
                f((5 + u, 4 * y + v, t))
                for u, v in [(-0.2, -0.2), (-0.2, 3.2), (3.2, 3.2), (3.2, -0.2)]
            ]
            poly(corners, "#f4f5f7", "#c7cacf", 0.38, 0.1, 0.77)
    for a, b in sorted(E):
        if (a, b) in joins:
            continue
        temporal = a[2] != b[2]
        line(
            f(a),
            f(b),
            "#777a80" if temporal else "#505359",
            0.59 if temporal else 0.76,
            1.5 if temporal else 2,
            ls=(0, (2.7, 2.2)) if temporal else "-",
        )
    for a, b in joins:
        line(f(a), f(b), "white", 3.2, 3)
        line(f(a), f(b), green, 1.7, 4)
    for q in S:
        site(f(q), colour(q), r, ratio=0.62)


def resource():
    A, B, joins = blocks()
    page(510, 247)

    def f(q):
        x, y, t = q
        return 67 - 12 * (x - 5) + 27 * (y - 8), 41 + 10 * (x - 5) + 3.6 * (
            y - 8
        ) + 46 * t

    def g(q):
        x, y, t = q
        return 222 - 11 * (x - 5) + 26 * (y - 8) + 89 * (y > 11.5), 35 + 10 * (
            x - 5
        ) + 3.4 * (y - 8) + 46 * t

    lattice(*A[:2], f, 4.65)
    lattice(*B[:2], g, 4.2, joins)
    label(5, 235, "(a)", size=11, ha="left")
    label(170, 235, "(b)", size=11, ha="left")
    for z in range(4):
        label(11, 71 + 46 * z, "$t=%d$" % z, size=8.7)
    axes(165, 34, 0.94)
    label(86, 234, "One 48-qubit resource", size=11)
    label(341, 234, r"Join along $y$ with eight new CZ gates", size=11)
    for x, c, s in [(14, blue, "Primal checks"), (102, red, "Dual checks")]:
        site((x, 11), c, 4.2, ratio=0.62)
        label(x + 9, 11, s, size=9.4, ha="left")
    for x, c, s, d in [
        (184, ink, "In-plane CZ", "-"),
        (288, gray, "Temporal CZ", (0, (2.7, 2.2))),
        (405, green, "New CZ gate", "-"),
    ]:
        line((x, 11), (x + 22, 11), c, 1.6 if c == green else 0.74, ls=d)
        label(x + 29, 11, s, size=9.4, ha="left")
    save("resource")


if __name__ == "__main__":
    resource()
