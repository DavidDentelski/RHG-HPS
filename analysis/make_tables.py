"""Construct the numerical bodies of S1-S41. Templates contain only layout and prose."""

import re
import shutil
from output import ROOT, BUILD


def row(*parts):
    return " & ".join(map(str, parts)) + r"\\"


def setup():
    from rhg_sweep.model import Model

    def caps(T, j):
        # Match the local-frame termination of prefix_model.Model.circuit.
        stop = T + 1 + ((T + j) % 2)
        return (
            "$"
            + ",".join(
                str(k) if k < 0 else "T" if k == T else "T+1"
                for k in range(-2 + j, stop)
                if not 0 <= k < T
            )
            + "$"
        )

    for T in [4, 5]:
        yield row("$T$ " + ("odd" if T % 2 else "even"), caps(T, 0), caps(T, 1))
    model = Model(9, 4)
    names = [
        "Prepare tiles",
        "Merge boundary pieces",
        "Pair along $y$",
        "Pair along $x$",
        "Complete the $x$ direction",
        "Complete the $y$ direction",
    ]
    for i, text in enumerate(names):
        nodes = model.levels[0, i]
        yield row(i, text, len(nodes), sum(len(x.known) for x in nodes))


def basis(r, tag=""):
    return row(
        r["T"],
        r"$%d\to %d$" % (r["d"], r["d"] + 2) + tag,
        *(f"{x:,}" for arm in ("ps", "std") for x in r[arm]),
    )


def alternative_schedule(grid, variants):
    """Compute the check count for the allocation in Sec. IX B."""
    from rhg_sweep.depth_model import Model
    from rhg_sweep.depth_schedule import sections
    import json

    key = (16, 7, 3)
    (alt,) = (r for r in variants if (r["T"], r["d"], r["p_per_mille"]) == key)
    assert alt["std"] == grid[key]["std"]
    replay = json.loads((ROOT / "experiments/memory/replay.json").read_bytes())
    levels = replay["T16_d7_p003_Prior"]["schedule"]["levels"]
    assert levels == [4, 4, 3, 3]
    regions = sections(Model(alt["d"], alt["T"]), levels)
    return dict(alt, levels=sum(len(region.known) for region in regions))


def bodies(mem, low, gate, gaps):
    import measurements, low_noise, gap_data, gate_plots, tailored_data, algorithm_plots

    grid, variants = mem
    yield from setup()
    yield from (
        measurements.entry(grid[k])
        for k in sorted(grid, key=lambda x: (x[0], x[2], x[1]))
    )
    alternative = alternative_schedule(grid, variants)
    yield measurements.entry(alternative)
    yield from (l for l in low_noise.table_rows(low) if " & " in l)
    for rows, ps in [(grid, [3, 4, 5]), (low, [20, 25])]:
        for p in ps:
            for t, d, q in sorted(rows):
                if p == q:
                    yield basis(dict(rows[t, d, q], T=t, d=d))
            if p == 3:
                yield basis(alternative, " (alt.)")
    cases, tests, times = gaps
    yield from (
        l
        for l in gap_data.summary(tests, times)
        if l.startswith(("Count &", "Frozen &", "Partial &"))
    )
    for args in [
        (gap_data.LOCAL, 4, 7),
        (gap_data.LOCAL, 8, 11),
        (gap_data.SEG, 4, 11),
    ]:
        yield from (l for l in gap_data.details(cases, tests, *args) if l[0].isdigit())
    yield from (l for l in gate_plots.record(gate) if " & " in l)
    yield from tailored_data.calculate(gate)
    for fields in algorithm_plots.table_rows():
        yield row(*fields)


def render(*args):
    from collections import defaultdict

    out = BUILD / "supplementary"
    out.mkdir(exist_ok=True, parents=True)
    source = ROOT / "supplementary"
    for file in ["main.tex", "references.bib"]:
        shutil.copyfile(source / file, out / file)
    grid = args[0][0]
    wins = sum(r["low"] > 0 for r in grid.values())
    (out / "status.tex").write_text(rf"{wins}\ of {len(grid)}", encoding="ascii")
    it = iter(bodies(*args))
    records = defaultdict(list)

    def insert(match):
        i = int(match.group(1))
        line = next(it)
        records[i].append(line)
        return line

    for name in [
        "supplement",
        "tables",
        "low_noise_tables",
        "gap_tables",
        "gate_tables",
        "tailored_tables",
        "algorithm_tables",
    ]:
        template = (source / "templates" / (name + ".tex.in")).read_text(
            encoding="utf8"
        )
        content = re.sub(r"@@S(\d+)@@", insert, template)
        (out / (name + ".tex")).write_text(content, encoding="utf8")
    assert next(it, None) is None and set(records) == set(range(1, 42))
    import json

    (BUILD / "table_rows.json").write_text(
        json.dumps(records, indent=2), encoding="utf8"
    )
    print(
        f"Rebuilt {len(records)} tables, {sum(map(len, records.values()))} data rows."
    )
