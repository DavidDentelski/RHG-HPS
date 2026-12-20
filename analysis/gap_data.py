"""Reproduce the memory gap figure and supplementary tables from the verified comparison."""

from collections import Counter
from statistics import median
import csv, hashlib, json, math
from plots import HERE, plt, series, savefig, Line2D

DATA = HERE / "gap_confirmation_v1"
AWS = DATA
LOCAL = "gap_vs_count"
SEG = "hierarchy_vs_segment"
SCORES = ("frozen", "partial")


def checked(path, expected):
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == expected
    return b


def inputs():
    sha = "5ad45054bf89e5a12ba12cd5dcabfbbb2d8cec0b4b84569d6fb408897e876737"
    doc = json.loads(checked(AWS / "report.json", sha))
    check = json.loads((AWS / "recheck.json").read_bytes())
    assert check["verified"] and check["report"] == sha and check["batches"] == 44343
    assert doc["mode"] == "confirmation"
    timing = checked(
        DATA / "timing.csv",
        "8e2a04259ee22639876414f23f76367d1db1c302606877e9e462f466e34ffcfe",
    )
    times = {
        f"{r['d']}_{r['T']}_{round(1000 * float(r['p']))}": r
        for r in csv.DictReader(timing.decode().splitlines())
    }
    cases = doc["cases"]
    assert set(cases) == set(times) and len(cases) == 72
    assert sum(x["nh"] for x in cases.values()) == 922050000
    assert sum(x["ns"] for x in cases.values()) == 141875000
    assert sum(x.get("groups", 0) for x in cases.values()) == 7144
    assert (
        sum(x.get("groups", 0) * 63 * len(x.get("parts", [])) for x in cases.values())
        == 542808
    )
    tests = {(r["case"], r["test"], r["score"]): r for r in doc["contrasts"]}
    assert len(tests) == len(doc["contrasts"]) == 234
    assert sum(r["within5"] for r in tests.values()) == 228
    assert round(max(r.get("margin_pp", 0) for r in tests.values()), 2) == 5.40
    for name, c in cases.items():
        assert (
            c["resources_pass"]
            and max(c["upper95"]) <= c["budget"]
            and c["peak"] <= c["cap"]
        )
        assert bool(c["ns"]) == bool(times[name]["seg_partial_PS_ms"])
        if c["ns"]:
            assert c["segment_peak"] <= c["cap"] and math.isclose(
                sum(c["parts"]), c["expected"]
            )
        for j in [0, 2, 3]:
            assert math.isclose((c["fx"][j] + c["fz"][j]) / (2 * c["nh"]), c["mean"][j])
        for t in [LOCAL, SEG] if c["ns"] else [LOCAL]:
            for j, s in enumerate(SCORES, 2):
                r = tests[name, t, s]
                x, y = (
                    (c["mean"][j], c["mean"][0])
                    if t == LOCAL
                    else (c["mean"][0], c["seg_mean"][j])
                )
                assert abs(r["reduction"] - 100 * (1 - x / y)) < 1e-8
                if r["status"] == "identical":
                    assert t == LOCAL and c["different"][j] == 0
                    continue
                vx, vy, xy = (
                    (c["cov"][j][j], c["cov"][0][0], c["cov"][0][j])
                    if t == LOCAL
                    else (c["cov"][0][0], c["seg_cov"][j][j], 0)
                )
                w = 1.95996398454 * math.sqrt(vx / x**2 + vy / y**2 - 2 * xy / x / y)
                assert abs(r["lo"] - 100 * (1 - x / y * math.exp(w))) < 1e-7
                assert abs(r["hi"] - 100 * (1 - x / y * math.exp(-w))) < 1e-7
    assert (
        round(
            median(
                100 * (1 - c["mean"][0] / c["seg_mean"][0])
                for c in cases.values()
                if c["ns"]
            ),
            1,
        )
        == 67.1
    )
    for t in [SEG, LOCAL]:
        rows = sorted(
            [r for r in tests.values() if r["test"] == t], key=lambda r: r["p"]
        )
        adj = 0
        for i, r in enumerate(rows):
            adj = max(adj, min(1, (len(rows) - i) * r["p"]))
            assert abs(r["holm_p"] - adj) < 1e-10
        for s in SCORES:
            group = [r for r in rows if r["score"] == s]
            delta = [r["reduction"] for r in group if r["status"] != "identical"]
            assert (
                round(median(delta), 1)
                == {
                    (SEG, "frozen"): 57.9,
                    (SEG, "partial"): 59.8,
                    (LOCAL, "frozen"): 1.8,
                    (LOCAL, "partial"): 2.5,
                }[t, s]
            )
            if t == SEG:
                assert len(group) == 45 and all(
                    r["holm_p"] < 0.05 and r["lo"] > 0 for r in group
                )
    check_empty_syndromes(tests)
    return cases, tests, times


def check_empty_syndromes(tests):
    """Reproduce the sensitivity check below S14 without drawing new samples."""
    with (DATA / "empty_syndrome.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["d"], r["T"], r["p_per_mille"], r["node"]) for r in rows]
    assert len(set(keys)) == len(rows) == 390
    for score, expected in (("frozen", (0, 0)), ("partial", (18, 10))):
        affected = []
        for key, row in zip(keys, rows):
            # If the cutoff falls within or before the empty pattern's tie
            # group, score ranking alone can reject an empty syndrome.
            target = float(row["target_pass"])
            mass = float(row[score + "_mass_through_empty"])
            assert 0 < target < 1 and 0 <= mass <= 1 + 1e-12
            if mass > target + 1e-12:
                affected.append("_".join(key[:3]))
        excluded = set(affected)
        assert (len(affected), len(excluded)) == expected
        if score == "partial":
            reductions = {
                case: r["reduction"]
                for (case, test, method), r in tests.items()
                if test == LOCAL and method == score and r["status"] != "identical"
            }
            assert len(reductions) == 68 and excluded <= reductions.keys()
            remaining = [x for k, x in reductions.items() if k not in excluded]
            assert len(remaining) == 58 and round(median(remaining), 1) == 2.6


def plot(cases, tests):
    fig, axes = plt.subplots(1, 2, figsize=(7.02, 2.88))
    fig.subplots_adjust(left=0.087, right=0.976, top=0.783, bottom=0.166, wspace=0.315)
    for ax, t, title, lim, ticks in zip(
        axes,
        [SEG, LOCAL],
        ["(a)  Local counting vs segment gaps", "(b)  Local gaps vs local counting"],
        [(28, 84), (-7.6, 13.4)],
        [range(30, 81, 10), range(-6, 13, 3)],
    ):
        ax.set_title(title, pad=5)
        ax.set_axisbelow(True)
        ax.set(
            xlim=lim,
            ylim=lim,
            xticks=ticks,
            yticks=ticks,
            xlabel="Reduction for frozen gap (%)",
            ylabel="Reduction for partial gap (%)",
        )
        # The first panel reports reductions relative to the gap controllers.
        if t == SEG:
            ax.set_xlabel("Reduction vs frozen gap (%)")
            ax.set_ylabel("Reduction vs partial gap (%)")
        ax.grid(lw=0.45, ls="--", alpha=0.43)
        ax.plot(lim, lim, color="#526173", lw=0.8, ls="--", zorder=1)
        ax.tick_params(width=0.6, length=2.4, pad=2)
        if t == LOCAL:
            ax.axhline(0, lw=0.72, color="#707784")
            ax.axvline(0, lw=0.72, color="#707784")
        for d, color, marker in series:
            xy = [
                [tests[k, t, s]["reduction"] for s in SCORES]
                for k, c in cases.items()
                if int(k[0]) == d
                and (k, t, "frozen") in tests
                and tests[k, t, "frozen"]["status"] != "identical"
            ]
            assert all(lim[0] < v < lim[1] for pair in xy for v in pair)
            ax.scatter(
                *zip(*xy),
                s=19 if d != 9 else 24,
                c=color,
                marker=marker,
                edgecolors="white",
                linewidths=0.45,
                alpha=0.92,
                zorder=3,
            )
    items = [
        Line2D([], [], marker=m, ms=5, color=c, ls="none", label=rf"$d={d}$")
        for d, c, m in series
    ]
    fig.legend(
        handles=items,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.531, 0.982),
        borderaxespad=0,
        framealpha=0.91,
        handletextpad=0.25,
        columnspacing=1.7,
        fontsize=8,
    )
    savefig(fig, "gap_comparison")


def tab(head, spec, size=8.6, skip=10.8):
    return [
        r"\par\medskip\begingroup\centering\fontsize{%s}{%s}\selectfont" % (size, skip),
        r"\setlength{\tabcolsep}{1.6pt}\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"
        + spec
        + r"@{}}\toprule",
        head + r"\\\midrule",
    ]


end = r"\bottomrule\end{tabular*}\par\endgroup"


def row(*xs):
    return " & ".join(str(x) for x in xs) + r"\\"


def summary(tests, times):
    lines = [
        r"\clearpage\hypertarget{gap-record}{}\section*{Memory post-selection with gap scores}",
        r"\noindent\textbf{Independent confirmation.} The local score comparison reports $100(1-\mathcal L_{\rm local\,gap}/\mathcal L_{\rm local\,count})$. For whole segments it is $100(1-\mathcal L_{\rm local\,count}/\mathcal L_{\rm segment\,gap})$. Positive reductions favor the numerator policy. The two scores share a counting reference. See Appendix~\ref{app:gaps} for the matched budgets and interval construction.",
        r"\subsection*{Error reductions and uncertainty}",
        r"\noindent Medians and ranges (\%) exclude identical policies ($\equiv$). The $+$, $-$ and $?$ columns count pointwise 95\% intervals above, below and containing zero. Holm counts positive results after correction at 5\% in each family. No negative result survives correction. The last column counts intervals with both margins within five percentage points, including exact equalities.",
    ]
    lines += tab(
        r"Score & Settings & Median & Range & $+$ & $-$ & ? & $\equiv$ & Holm & Within 5 pp",
        "lrrrrrrrrr",
        9,
        12,
    )
    for t, label in [
        (SEG, "Local counting relative to a whole-segment gap test"),
        (LOCAL, "Local gap test relative to local counting"),
    ]:
        lines.append(r"\multicolumn{10}{@{}l}{\emph{" + label + r"}}\\")
        for s in SCORES:
            g = [r for (_, fam, score), r in tests.items() if fam == t and score == s]
            v = [r["reduction"] for r in g if r["status"] != "identical"]
            cnt = Counter(r["status"] for r in g)
            lines.append(
                row(
                    s.title(),
                    len(g),
                    f"{median(v):.2f}",
                    r"$[%.2f,%.2f]$" % (min(v), max(v)),
                    *(
                        cnt[k]
                        for k in ["positive", "negative", "unresolved", "identical"]
                    ),
                    sum(r["holm_p"] < 0.05 and r["lo"] > 0 for r in g),
                    sum(r["within5"] for r in g),
                )
            )
        if t == SEG:
            lines.append(r"\midrule")
    lines += [
        end,
        r"\medskip\noindent The single interval favoring counting over a local frozen gap occurs at $d=7$, $T=4$, $p=0.3\%$. An unresolved comparison does not establish equivalence. The 27 settings outside the segment peak limit remain in the local comparison.",
        r"\hypertarget{gap-timing}{}\subsection*{Classical cost per accepted memory}",
        r"\noindent Entries give the median across settings with the range in brackets. The separate benchmark covers 72 hierarchical and 45 whole-segment settings. Online times include all retries. Setup is the additional cost of the local gap tables per setting, excluding calibration common to all scores. A dash means no gap computation. See Appendix~\ref{app:gap-time}.",
    ]

    def fmt(k, places, drop=False):
        v = [
            float(r[k])
            for name, r in times.items()
            if r[k] and (not drop or name != "5_11_4")
        ]
        assert len(v) == (45 if k.startswith("seg") else 72) - drop
        if drop:
            return f"{median(v):.{places}f}"
        return r"$%.*f\;[%.*f,%.*f]$" % (
            places,
            median(v),
            places,
            min(v),
            places,
            max(v),
        )

    lines += tab(
        r"Local score & Online time ($\mu$s) & Offline gap setup (s)", "lrr", 9, 12
    )
    for s in ("count", *SCORES):
        lines.append(
            row(
                s.title(),
                fmt("h_" + s + "_PS_us", 2),
                "---" if s == "count" else fmt("h_" + s + "_offline_gap_s", 2),
            )
        )
    lines += [end]
    lines += tab(
        r"Segment score & References supplied (ms) & Fresh references included (ms)",
        "lrr",
        9,
        12,
    )
    for s in ("count", *SCORES):
        lines.append(
            row(
                s.title(),
                fmt("seg_" + s + "_PS_supplied_refs_ms", 5 if s == "count" else 2),
                fmt("seg_" + s + "_PS_ms", 3 if s == "count" else 1),
            )
        )
    lines += [
        end,
        r"\medskip\noindent For a segment, supplying the reference scores in advance leaves one candidate score and the rank calculation online. The last column adds the cost of generating and scoring 63 independent synthetic records for every physical attempt. The compiled count and matching implementations differ. These times cannot be interpreted as a universal speed ratio.",
        r"\par\medskip\noindent\textbf{Timing sensitivity.}",
        r"Dropping the exploratory timing at $d=5$, $T=11$, $p=0.4\%%$ leaves the three local online medians unchanged to two decimal places. Median setup times become $%s$ and $%s$ seconds. With references supplied, the segment gap medians become $%s$ and $%s$ milliseconds. All error estimates use the corrected policy at this setting."
        % tuple(
            fmt(k, 2, True)
            for k in [
                "h_frozen_offline_gap_s",
                "h_partial_offline_gap_s",
                "seg_frozen_PS_supplied_refs_ms",
                "seg_partial_PS_supplied_refs_ms",
            ]
        ),
    ]
    return lines


def band(r):
    if r["status"] == "identical":
        return r"$\equiv$"

    def fmt(v):
        text = f"{v:.1f}"
        if abs(v) < 0.05:
            text = f"{v:.2f}"
        if 0 < abs(v) < 0.005:
            text = f"{v:.5f}"
        return text

    star = r"\mbox{*}" if r["holm_p"] < 0.05 else ""
    return r"$%s\,[%s,%s]%s$" % (fmt(r["reduction"]), fmt(r["lo"]), fmt(r["hi"]), star)


def details(cases, tests, t, start, stop):
    seg = t == SEG
    lines = [r"\clearpage"]
    if seg:
        lines += [
            r"\section*{Local counting relative to whole-segment gap tests}",
            r"\noindent The 45 feasible settings below use the same local count rates as the preceding two tables. $N$ counts unselected proposals in millions and $G$ counts independent reference groups. The segment peak is paired with its limit. Rates per million come from weighted proposals, with columns for segment count ($C$), frozen gap ($F$) and approximate partial gap ($P$). Segment count is a descriptive control. The last columns give the reduction (\%) for local counting relative to each segment gap and the pointwise 95\% interval. All 90 remain significant after Holm correction.",
        ]
        lines += tab(
            r"$T$ & $p$ (\%) & $d$ & $N$ & $G$ & Peak/cap & $C$ & $F$ & $P$ & vs frozen & vs partial",
            "rrrrrrrrrrr",
            9,
            10.4,
        )
    else:
        lines += [
            r"\section*{Local scores at fixed retry locations, "
            + str(start)
            + " to "
            + str(stop)
            + " planes}",
            r"\noindent $N$ is the number of accepted memories in millions per policy. The three rates are mean logical failures per million for count ($C$), frozen gap ($F$) and approximate partial gap ($P$). Reductions (\%) are relative to local counting, with pointwise 95\% intervals. A star marks a difference surviving Holm correction over 144 comparisons. The symbol $\equiv$ denotes identical policies. Preparations give the observed means including retries in the order $C/F/P$, rounded to the nearest qubit, followed by the budget. All three policies have the same peak.",
        ]
        lines += tab(
            r"$T$ & $p$ (\%) & $d$ & $N$ & $C$ & $F$ & $P$ & Frozen vs $C$ & Partial vs $C$ & Preps & Limit & Peak/cap",
            "rrrrrrrrrrrr",
            9,
            12.7,
        )
    n = 0
    last = None
    for T in range(start, stop + 1):
        for p in (3, 4, 5):
            for d in (5, 7, 9):
                k = f"{d}_{T}_{p}"
                c = cases[k]
                if seg and not c["ns"]:
                    continue
                if n and T != last:
                    lines.append(r"\midrule")
                last = T
                n += 1
                prefix = [T, f"{p / 10:.1f}", d, f"{c['ns' if seg else 'nh'] / 1e6:g}"]
                vals = c["seg_mean" if seg else "mean"]
                rates = [f"{vals[i] * 1e6:.2f}" for i in [0, 2, 3]]
                reductions = [band(tests[k, t, s]) for s in SCORES]
                peak = f"{c['segment_peak' if seg else 'peak']}/{c['cap']}"
                if seg:
                    lines.append(
                        row(
                            *prefix,
                            c["groups"],
                            peak,
                            *rates,
                            *(v.replace(r"\mbox{*}", "") for v in reductions),
                        )
                    )
                else:
                    q = "/".join(f"{c['charge'][i]:.0f}" for i in [0, 2, 3])
                    lines.append(
                        row(*prefix, *rates, *reductions, q, c["budget"], peak)
                    )
    assert n == (45 if seg else 36)
    lines.append(end)
    return lines
