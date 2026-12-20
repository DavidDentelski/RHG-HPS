from pathlib import Path
import json, hashlib, os, uuid


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = (
        json.dumps(
            obj, sort_keys=True, default=lambda x: x.item(), separators=(",", ":")
        )
        + "\n"
    )
    temp = path.with_suffix(".tmp" + uuid.uuid4().hex)
    temp.write_text(raw)
    os.replace(temp, path)


def meta(m):
    return dict(
        d=m.d,
        bulk=len(m.Q),
        T=m.T,
        tests=m.job.tests,
        signs=m.job.signs,
        checks=m.meta,
        sha256=[hashlib.sha256(str(c).encode()).hexdigest() for c in m.circs],
    )


def seedof(root, job, rate, group):
    return int(
        hashlib.sha256(str((root, job.name, rate, group)).encode()).hexdigest()[:15], 16
    )
