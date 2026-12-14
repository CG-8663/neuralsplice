"""bitexact.trace.v1 layer bisection. A diagnostic, not an admission.

arXiv:2612.14014: on a receipt disagreement the two sides publish per-stage
int64 residual hashes for the L+2 stages. A causal prefix check finds the
earliest diverging stage in ceil(log2(L+2)) rounds. The committed x_in at
that boundary is one single-layer replay; without it the fallback is a full
prefill. This does not make stock CUDA and Metal bit-identical. It names the
first committed residual that differs, and only if both hashes are of the
same causal int64 state.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys

TRACE = "bitexact.trace.v1"
_HASH = re.compile(r"^[0-9a-f]{64}$")
_WITNESS = re.compile(r"^[0-9a-f]*$")


class TraceError(ValueError):
    """The trace is not a float-free causal residual commitment."""


def probe_cap(n: int) -> int:
    """ceil(log2(n)) for n > 1; one look when a single stage is the whole trace."""
    if n < 1:
        return 0
    return (n - 1).bit_length() or 1


def rfc6962_root(leaves: list[bytes]) -> str:
    """RFC 6962 Merkle root. Empty tree is SHA-256 of the empty string."""
    if not leaves:
        return hashlib.sha256().hexdigest()

    def node(chunk: list[bytes]) -> bytes:
        if len(chunk) == 1:
            return hashlib.sha256(b"\x00" + chunk[0]).digest()
        k = 1 << (len(chunk).bit_length() - 1)
        if k == len(chunk):
            k >>= 1
        return hashlib.sha256(b"\x01" + node(chunk[:k]) + node(chunk[k:])).digest()

    return node(leaves).hex()


def commit_int64(values: list[int]) -> str:
    """SHA-256 of little-endian int64 words. Floats are not a residual."""
    raw = bytearray()
    for value in values:
        if type(value) is not int or isinstance(value, bool) or not -2**63 <= value < 2**63:
            raise TraceError("residual words must be signed int64")
        raw += int(value).to_bytes(8, "little", signed=True)
    return hashlib.sha256(raw).hexdigest()


def _no_floats(obj, path: str) -> None:
    if type(obj) is float:
        raise TraceError(f"float forbidden at {path}")
    if isinstance(obj, dict):
        for key, value in obj.items():
            _no_floats(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            _no_floats(value, f"{path}[{i}]")


def _stages(trace: dict) -> list[dict]:
    if not isinstance(trace, dict):
        raise TraceError("trace must be an object")
    _no_floats(trace, "trace")
    if trace.get("version") != TRACE or trace.get("causal") is not True:
        raise TraceError("trace must be a causal bitexact.trace.v1 residual commitment")
    stages = trace.get("stages")
    if not isinstance(stages, list) or not stages:
        raise TraceError("trace needs at least one stage")
    parsed = []
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict):
            raise TraceError(f"stage {i} is not an object")
        name, digest = stage.get("name"), stage.get("hash")
        if type(name) is not str or not name or not _HASH.fullmatch(str(digest or "")):
            raise TraceError(f"stage {i} needs a name and a 64-hex residual hash")
        witness = stage.get("x_in", "")
        if type(witness) is not str or not _WITNESS.fullmatch(witness) or len(witness) % 2:
            raise TraceError(f"stage {i} x_in must be even-length hex or omitted")
        op = stage.get("op", name)
        if type(op) is not str or not op:
            raise TraceError(f"stage {i} op must be a string")
        parsed.append({"name": name, "hash": digest, "op": op, "x_in": witness})
    leaves = [bytes.fromhex(stage["hash"]) for stage in parsed]
    root = rfc6962_root(leaves)
    if "root" in trace and trace["root"] != root:
        raise TraceError("trace root is not the RFC 6962 commitment of its stage hashes")
    return parsed


def _search(n: int, equal) -> tuple[int, list[int]]:
    """Earliest index that is not equal, or n if every probed prefix matches."""
    lo, hi = 0, n
    probed: list[int] = []
    while lo < hi:
        mid = (lo + hi) // 2
        probed.append(mid)
        if equal(mid):
            lo = mid + 1
        else:
            hi = mid
    return lo, probed


def diagnose(left: dict, right: dict) -> dict:
    """Name the first diverging stage. probes is the causal search, not a scan."""
    a, b = _stages(left), _stages(right)
    if [stage["name"] for stage in a] != [stage["name"] for stage in b]:
        raise TraceError("the two traces do not name the same stage sequence")
    if [stage["op"] for stage in a] != [stage["op"] for stage in b]:
        raise TraceError("the two traces do not name the same ops")
    n = len(a)
    cap = probe_cap(n)
    roots = rfc6962_root([bytes.fromhex(s["hash"]) for s in a]), rfc6962_root(
        [bytes.fromhex(s["hash"]) for s in b]
    )
    if roots[0] == roots[1]:
        return {
            "version": TRACE,
            "diverged": False,
            "stage_index": None,
            "stage": None,
            "op": None,
            "probes": 0,
            "probe_cap": cap,
            "replay": "none",
            "x_in": None,
            "engines": [left.get("engine"), right.get("engine")],
        }
    index, probed = _search(n, lambda mid: a[mid]["hash"] == b[mid]["hash"])
    if len(probed) > cap:
        raise TraceError(f"bisection used {len(probed)} probes; cap is {cap}")
    stage = a[index]
    left_in, right_in = stage["x_in"], b[index]["x_in"]
    if left_in and right_in and left_in != right_in:
        witness, replay = "", "full-prefill"
    else:
        witness = left_in or right_in
        replay = "single-layer" if witness else "full-prefill"
    return {
        "version": TRACE,
        "diverged": True,
        "stage_index": index,
        "stage": stage["name"],
        "op": stage["op"],
        "probes": len(probed),
        "probe_cap": cap,
        "probe_indices": probed,
        "replay": replay,
        "x_in": witness or None,
        "engines": [left.get("engine"), right.get("engine")],
    }


def diagnose_json(raw: str) -> int:
    try:
        req = json.loads(raw or "null")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not isinstance(req, dict):
        print("body must be an object", file=sys.stderr)
        return 2
    try:
        found = diagnose(req.get("left"), req.get("right"))
    except TraceError as exc:
        json.dump({"diverged": None, "error": str(exc)}, sys.stdout)
        sys.stdout.write("\n")
        return 1
    json.dump(found, sys.stdout)
    sys.stdout.write("\n")
    return 0 if not found["diverged"] else 1


def _main(argv: list[str]) -> int:
    if argv != ["bisect"]:
        print("usage: bisect.py bisect", file=sys.stderr)
        return 2
    return diagnose_json(sys.stdin.read())


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
