"""Random alternating Clifford ensemble, local RHG compiler and frozen manifests."""

from pathlib import Path
import hashlib, json, sys
import numpy as np
import stim
from circuit import Job
from common import save

CIRCUIT_MASTER = 620261215
PILOT_MASTER = 815679331


def digest(o):
    return hashlib.sha256(
        json.dumps(o, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def label(w):
    return str(w)[1:].replace("_", "I")


def hh(frame):
    h = stim.Circuit()
    z = [i for i, b in enumerate(frame) if b]
    if z:
        h.append("H", z)
    return h


def generate(n, L, index, key=CIRCUIT_MASTER):
    assert n in (4, 5) and L % 2 == 0 and L >= 2

    def rng(s):
        return np.random.default_rng([key, n, L, index, s])

    a, b, c, t = rng(1), rng(2), rng(3), rng(4)
    init = "".join(a.choice(list("XZ"), size=n))
    pick = int(t.integers(n))
    q = stim.Circuit()
    local = stim.Circuit()
    frames = []
    rounds = []
    for j in range(L // 2):
        perm = list(map(int, b.permutation(n)))
        frame = [None] * n
        pairs = []
        for r in range(n // 2):
            x, y = sorted(perm[2 * r : 2 * r + 2])
            frame[x] = int(c.integers(2))
            frame[y] = 1 - frame[x]
            if b.integers(2):
                x, y = y, x
            pairs.append([x, y])
        bye = perm[-1] if n % 2 else None
        if bye is not None:
            frame[bye] = int(c.integers(2))
        rounds.append(dict(pairs=pairs, idle=bye))
        frames.append(frame)
    frames.append(list(map(int, c.integers(2, size=n))))
    cross = {}
    folds = {}
    for j, r in enumerate(rounds):
        f = frames[j]
        g = frames[j + 1]
        r["CX_planes"] = []
        r["one_qubit"] = []
        r["fold_planes"] = []
        for x, y in r["pairs"]:
            assert f[x] != f[y]
            q.append("CX", [x, y])
            plane = 4 * (2 * j + 1) + f[x]
            r["CX_planes"].append(plane)
            cross.setdefault(plane, []).append((x, y))
            if f[x]:
                local.append("H", [x, y])
            local.append("CZ", [x, y])
            if f[x]:
                local.append("H", [x, y])
        q.append("TICK")
        for i in range(n):
            if f[i] != g[i]:
                q.append("H", [i])
                r["one_qubit"].append("H")
                r["fold_planes"].append(None)
            else:
                q.append("S", [i])
                r["one_qubit"].append("S")
                plane = 4 * (2 * j + 2) + f[i]
                r["fold_planes"].append(plane)
                folds[i, plane] = 1
                if f[i]:
                    local.append("H", [i])
                local.append("S", [i])
                if f[i]:
                    local.append("H", [i])
        q.append("TICK")
    start, end = hh(frames[0]), hh(frames[-1])
    assert stim.Tableau.from_circuit(start + local) == stim.Tableau.from_circuit(
        q + end
    )
    source = stim.PauliString("I" * pick + init[pick] + "I" * (n - pick - 1))
    dest = source.after(q)
    assert dest.before(q) == source
    locin = label(stim.PauliString(init).after(start))
    locout = dest.after(end)
    job = Job(
        f"rand_w{n}_L{L:02}_{index:03}",
        n,
        4 * L + 5,
        cross,
        locin,
        "?" * n,
        [("target", label(source.after(start)), label(locout))],
        folds=folds,
    )
    assert job.signs == [int(locout.sign.real)]
    circ = stim.Circuit()
    for i, v in enumerate(init):
        circ.append("R" if v == "Z" else "RX", [i])
    circ += q
    mpp = "*".join(f"{w}{i}" for i, w in enumerate(label(dest)) if w != "I")
    circ += stim.Circuit("MPP " + ("!" if dest.sign.real < 0 else "") + mpp)
    assert circ.count_determined_measurements() == 1 and not circ.reference_sample()[0]
    desc = dict(
        name=job.name,
        master=key,
        n=n,
        L=L,
        index=index,
        T=job.T,
        init=init,
        wire=pick,
        product=str(dest),
        input_product=str(source),
        local_init=locin,
        local_product=str(locout),
        frames=frames,
        rounds=rounds,
        logical_stim=str(circ),
    )
    return job, desc


def freeze(folder, key=CIRCUIT_MASTER, k=10):
    folder = Path(folder)
    rows = []
    for n in [4, 5]:
        for L in [4, 8, 12, 16]:
            for i in range(k):
                j, r = generate(n, L, i, key)
                target = folder / (j.name + ".json")
                if target.exists():
                    assert json.loads(target.read_text()) == r
                else:
                    save(target, r)
                (folder / (j.name + ".stim")).write_text(r["logical_stim"] + "\n")
                rows.append([j.name, digest(r)])
    assert len(set(u[1] for u in rows)) == len(rows)
    save(folder / "index.json", dict(master=key, replicates=k, entries=rows))
    print(len(rows), "frozen circuits", digest(rows))


if __name__ == "__main__":
    freeze(sys.argv[1], *map(int, sys.argv[2:]))
