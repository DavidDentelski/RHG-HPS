import hashlib
def hashes(m):
    return [hashlib.sha256(str(c).encode()).hexdigest() for c in m.circs]


def key(t,d,p):
    return f"T{t}_d{d}_p{p:03d}"
