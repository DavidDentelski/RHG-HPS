"""Draw the RHG graph and the two parity checks using the simulation coordinates."""

import figures as f
from figures import (
    ink,
    blue,
    red,
    green,
    gray,
    label,
    line,
    page,
    save,
    poly,
    site,
    arrow,
    colour,
)
from rhg_sweep.model import grid, nbr


def hierarchy():
    # Four interior tiles with the same pair ordering as the spatial schedule.
    Q, _ = grid(13, range(4))
    block = {q for q in Q if 9 <= q[0] < 17 and 8 <= q[1] < 16}

    def loc(q):
        return q[0] - 9, q[1] - 8, q[2]

    def tile(q):
        return tuple(u // 4 for u in loc(q)[:2])

    def stage(a, b):
        i, j = tile(a)
        u, v = tile(b)
        return 2 if i != u else 1 if j != v else 0

    edges = sorted((stage(a, b), a, b) for a in block for b in nbr(a) & block if a < b)
    assert len(block) == 4 * 48
    assert [sum(s == k for s, a, b in edges) for k in range(3)] == [4 * 72, 16, 16]
    assert all(
        sum(s == k and a[2] == b[2] == t for s, a, b in edges) == 4
        for k in (1, 2)
        for t in range(4)
    )
    assert all(a[2] == b[2] or s == 0 for s, a, b in edges)
    page(510, 440)
    xs = (79, 255, 431)
    for k, cx in enumerate(xs):
        label(
            cx,
            429,
            [
                r"(a)  Four 48-qubit resources",
                r"(b)  Join along $y$",
                r"(c)  Join along $x$",
            ][k],
            size=11.4,
        )

        # A small separation between tiles makes the two joining surfaces visible.
        def project(q, flat):
            x, y, t = loc(q)
            x -= 3.5
            y -= 3.5
            x += (1 if x > 0 else -1) * (0.92 if k < 2 else 0.52)
            y += (1 if y > 0 else -1) * (0.70 if k == 0 else 0.38 if k == 1 else 0)
            if flat:
                return cx + 13 * y, 84 + 13 * x
            return cx + 11.55 * y - 5 * x, 292 + 4.95 * x + 1.30 * y + 60 * (t - 1.5)

        for flat in (False, True):

            def proj(q):
                return project(q, flat)

            for t in [1] if flat else range(4):
                for i in range(2):
                    for j in range(2):
                        v = [
                            proj((9 + 4 * i + a, 8 + 4 * j + b, t))
                            for a, b in [
                                (-0.32, -0.32),
                                (-0.32, 3.32),
                                (3.32, 3.32),
                                (3.32, -0.32),
                            ]
                        ]
                        poly(v, "#f3f5f8", "#c7cdd3", 0.36, 0.2)
            for s, a, b in edges:
                if s > k or (flat and not a[2] == b[2] == 1):
                    continue
                p, q = proj(a), proj(b)
                if s == k and k:
                    line(p, q, "white", 3.2, 4)
                    line(p, q, green, 2.1 if flat else 1.72, 5)
                elif a[2] != b[2]:
                    line(p, q, "#9b9fa6", 0.43, 1, ls=(0, (2.4, 2.2)))
                else:
                    line(p, q, "#454a51", 0.98 if flat else 0.74, 2)
            for q in sorted(block):
                if flat and q[2] != 1:
                    continue
                site(
                    proj(q),
                    colour(q),
                    2.96 if flat else 2.51,
                    ratio=1 if flat else 0.75,
                )
    for x in (167, 343):
        arrow((x - 9, 292), (x + 10, 292), ink, 7, 0.88)
        arrow((x - 10, 84), (x + 10, 84), ink, 7, 0.88)
    label(255, 157, r"In-plane connections at $t=1$", size=10.5)
    for x in (8, 326):
        line((x, 157), (x + 176, 157), "#b4bbc0", 0.52)
    arrow((494, 35), (494, 47), ink, 5, 0.58)
    arrow((494, 35), (504, 35), ink, 5, 0.58)
    label(494, 53, "$x$", size=9)
    label(504, 28, "$y$", size=9)
    for x, c, s in [(33, blue, "Primal"), (111, red, "Dual")]:
        site((x, 10), c, 3.2, ratio=1)
        label(x + 8, 10, s, size=9.4, ha="left")
    for x, c, s, d in [
        (175, "#454a51", "Spatial CZ", "-"),
        (285, gray, "Temporal CZ", (0, (2.6, 2.1))),
        (403, green, "Added CZ", "-"),
    ]:
        line((x, 10), (x + 20, 10), c, 1.8 if c == green else 0.8, ls=d)
        label(x + 26, 10, s, size=9.4, ha="left")
    save("assembly")


def checks():
    (S, E, D, K), _, _ = f.blocks()
    supports = {colour(next(iter(nbr(c)))): nbr(c) for c in K}
    assert set.union(*map(set, supports.values())) == D
    assert all(
        len(v) == 6 and all(colour(q) == c for q in v) for c, v in supports.items()
    )
    page(510, 174)
    for j, (col, name) in enumerate([(blue, "Primal"), (red, "Dual")]):
        label(7, 66 - 21 * j, name + " check", col, 10, ha="left")
    xs = [108, 219, 330, 441]
    for t, cx in enumerate(xs):

        def proj(q):
            return cx + 21 * (q[1] - 9.5), 117 + 21 * (q[0] - 6.5)

        label(cx, 165, "$t=%d$" % t, size=10.5)
        for a, b in E:
            if a[2] == b[2] == t:
                line(proj(a), proj(b), "#686c74", 0.84)
        for q in sorted(S):
            if q[2] == t:
                site(proj(q), colour(q), 4.25, q not in D, ratio=1)
        for j, c in enumerate([blue, red]):
            count = sum(q[2] == t for q in supports[c])
            y = 66 - 21 * j
            for u in range(count):
                site((cx + (u - (count - 1) / 2) * 12, y), c, 3.6, ratio=1)
            if count and any(q[2] == t + 1 for q in supports[c]):
                label((xs[t + 1] + cx) / 2, y, r"$\times$", gray, 10)
    for x, op, s in [
        (118, False, "Measured in the tile"),
        (292, True, "Awaiting a connection"),
    ]:
        for j, c in enumerate([blue, red]):
            site((x + 11 * j, 13), c, 3.55, op, ratio=1)
        label(x + 21, 13, s, size=9.7, ha="left")
    save("checks")


if __name__ == "__main__":
    hierarchy()
    checks()
