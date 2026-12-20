"""Circuit expressed in local RHG axes. A frame swap denotes H, not a noisy extra pulse."""

from dataclasses import dataclass
import stim


@dataclass
class Job:
    name: str
    n: int
    T: int
    cross: dict  # gate plane -> list of disjoint pairs of patch ids
    initial: str  # local logical inputs
    final: str  # simultaneous local measurements or '?' (choose per test)
    tests: list  # name, local input, local output
    input_frame: str = ""
    output_frame: str = ""
    folds: dict = None

    def __post_init__(self):
        assert self.T % 4 == 1
        self.segs = (self.T - 1) // 4
        self.links = {}
        for t, pairs in self.cross.items():
            assert (t % 4 in (0, 1)) and 0 < t < self.T - 1
            for a, b in pairs:
                assert 0 <= a < self.n and 0 <= b < self.n and a != b
                assert (a, t) not in self.links and (b, t) not in self.links
                self.links[a, t] = b
                self.links[b, t] = a
        self.folds = self.folds or {}
        assert all(
            k not in self.links and k[1] % 4 in (0, 1) and k[1] < self.T - 1
            for k in self.folds
        )
        self.signs = []
        self.maps = []
        self.spec = []
        for label, src, dst in self.tests:
            self.compile(label, src, dst)

    def compile(self, label, src, dst):
        w = stim.PauliString(src)
        val = {}
        for t in range(-2, self.T + 2):
            x, z = w.to_numpy()
            for b in range(self.n):
                val[b, t] = bool((x if t % 2 == 0 else z)[b])
            for a, b in self.cross.get(t, []):
                c = stim.Circuit()
                if t % 2:
                    c.append("H", [a, b])
                c.append("CZ", [a, b])
                if t % 2:
                    c.append("H", [a, b])
                w = w.after(c)
            for (b, plane), direction in self.folds.items():
                if t == plane:
                    c = stim.Circuit()
                    if t % 2:
                        c.append("H", [b])
                    c.append("S" if direction == 1 else "S_DAG", [b])
                    if t % 2:
                        c.append("H", [b])
                    w = w.after(c)
        assert w.sign.real in (1, -1) and w.sign * w == stim.PauliString(dst), (
            label,
            w,
            dst,
        )
        self.signs.append(int(w.sign.real))
        add = {}
        params = []
        for b in range(self.n):
            # Even X or odd Z boundary. Inactive wires may use the common basis.
            pre = self.initial[b] if self.initial[b] != "?" else src[b]
            post = self.final[b] if self.final[b] != "?" else dst[b]
            assert src[b] in ("I", pre) and dst[b] in ("I", post)
            if pre == "I":
                pre = "X"
            if post == "I":
                post = "ZXZ"[b] if self.name == "ghz" else "X"
            assert pre in "XYZ" and post in "XYZ"
            lo = -2 if pre == "X" else -1
            hi = self.T - 1 if post == "X" else self.T
            if pre == "Y":
                lo = -2
                add[b, -2] = 1
            if post == "Y":
                hi = self.T + 1
                add[b, hi] = -1
            params.append((lo, hi, val, b))
        self.maps.append(val)
        self.spec.append((label, params, add))


def ghz():
    # Frame A is swapped on input and unswapped immediately before CX1,2.
    # Frame B stays swapped. Frame C stays unswapped.
    c = stim.Circuit("H 0\nCX 0 1 1 2")
    cases = []
    for j, (out, expected) in enumerate(
        zip(["XXX", "ZZI", "IZZ"], ["XZX", "ZXI", "IXZ"])
    ):
        orig = stim.PauliString("I" * j + "Z" + "I" * (2 - j))
        assert orig.after(c) == stim.PauliString(out)
        src = orig.after(stim.Circuit("H 0 1"))
        dst = stim.PauliString(out).after(stim.Circuit("H 1"))
        assert dst == stim.PauliString(expected)
        cases.append((out, str(src)[1:].replace("_", "I"), expected))
    return Job(
        "ghz", 3, 13, {4: [(0, 1)], 9: [(1, 2)]}, "XXZ", "???", cases, "110", "010"
    )
