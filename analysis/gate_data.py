"""Read an immutable snapshot of complete gate designs. No campaign writes or draws."""

import hashlib
import json
from output import DATA as HERE


def report(run, digest):
    raw = (HERE / run / "summary.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    return json.loads(raw)


def h_reports():
    grid = report(
        "h_memory_v1",
        "8938bf9a382af9133df54c8303dc200837b9f752e2581f91ea649ff5e3fc01ea",
    )
    repeat = report(
        "h_d5_p3_T5_confirm",
        "531ee9d621b0dc34f6c05dfc720287feaffac2318d152ab2e173514495c02856",
    )
    k = "H_d5_p3_T5"
    assert not grid["smoke"] and not repeat["smoke"] and list(repeat["main"]) == [k]
    assert (
        len(grid["main"]) == 18
        and len(grid["followup"]) == 5
        and not repeat["followup"]
    )
    for result, n in [(grid, 33925000), (repeat, 320000000)]:
        sample = result["main"][k]
        assert sample["standard"]["n"] == sample["policies"]["end"]["n"] == n
    return grid, repeat
