"""Joint-readout adapter for the new 4/5-wire ensemble. No measurement outcomes enter it."""
import stim


def physical_gates(job):
    # Circuit.compile propagates through each pair, then each fold, on every time plane.
    g = stim.Circuit()
    for t in range(job.T):
        for a, b in job.cross.get(t, ()):
            if t % 2:
                g.append("H", [a, b])
            g.append("CZ", [a, b])
            if t % 2:
                g.append("H", [a, b])
        for (wire, plane), sign in sorted(job.folds.items()):
            if t == plane:
                if t % 2:
                    g.append("H", [wire])
                g.append("S" if sign == 1 else "S_DAG", [wire])
                if t % 2:
                    g.append("H", [wire])
    return g


def ideal_circuit(desc):
    if desc is None:
        return stim.Circuit("H 0\nCX 0 1 1 2")
    # Independent state vector from the intended logical gates. Start in |0...0>.
    g = stim.Circuit()
    for inst in stim.Circuit(desc["logical_stim"]):
        if inst.name == "RX":
            g.append("H", inst.targets_copy())
        elif inst.name not in ("R", "MPP"):
            g.append(inst)
    for q, swapped in enumerate(desc["frames"][-1]):
        if swapped:
            g.append("H", [q])
    return g
