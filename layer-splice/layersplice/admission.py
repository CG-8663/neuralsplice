"""The Neural Conductor's launch decision for one model on one machine, kept.

`splice serve` measures every native arm, the routing door and any managed arm
before it serves, and starts only the fastest arm that is token-identical to
the native greedy reference. That measurement costs one model load per arm on
every start. The record kept here is what the Conductor learned from it: which
arm won, the native reference token IDs it was verified against, and the
measured speeds.

On the next start only the winning arm is measured. It is replayed when it
still produces the recorded reference token IDs exactly (100% token parity)
and is not slower than recorded by more than `REGRESSION_TOLERANCE`. Anything
else rolls the decision back: the record moves to its history with the reason
and every arm is measured again.

A record is never replayed on anything other than what it was measured on: the
host profile's hardware signature and the size and mtime of the model, the
door and every engine binary are part of it, and any change discards it.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

VERSION = 1
# Replayed arms are timed once, like the arm they replace; one run on a shared
# machine moves by a few percent. A replay slower than its record by more than
# this is a regression, and every arm is measured again.
REGRESSION_TOLERANCE = 0.10
HISTORY = 8
CHOICES = ("native", "door", "managed")


def identity(paths) -> dict:
    """Size and mtime of every file a decision depends on; None for a missing one."""
    found = {}
    for path in sorted({str(p) for p in paths if p}):
        try:
            st = os.stat(path)
        except OSError:
            found[path] = None
            continue
        found[path] = [st.st_size, st.st_mtime_ns]
    return found


def host_facts(profile_path: str) -> dict:
    """Hardware signature, power and thermal state from a host profile file.

    An unprofiled host has an empty signature: its decisions are keyed by the
    machine and binaries alone, and the first profile re-measures them.
    """
    try:
        data = json.loads(Path(profile_path).read_text()) if profile_path else {}
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {key: str(data.get(key) or "") for key in ("hardware_signature", "power", "thermal")}


def _profile_ok(profile) -> bool:
    ids = profile.get("ids") if isinstance(profile, dict) else None
    return bool(isinstance(profile, dict) and isinstance(profile.get("us_per_token"), (int, float))
                and profile["us_per_token"] > 0 and isinstance(ids, list) and ids
                and all(type(t) is int for t in ids) and isinstance(profile.get("samples"), list))


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("version") == VERSION else None


def load(path: Path, *, signature: str, files: dict) -> tuple[dict | None, str]:
    """(record, '') when the decision may be replayed, else (None, why not)."""
    data = _read(path)
    if data is None:
        return None, "no decision recorded" if not path.exists() else "unreadable record"
    if data.get("choice") not in CHOICES:
        return None, "no decision recorded"
    if not (_profile_ok(data.get("native")) and _profile_ok(data.get("winner"))
            and isinstance(data.get("native_cmd"), list)):
        return None, "unreadable record"
    if data.get("hardware_signature") != signature:
        return None, "measured on other hardware"
    if data.get("identity") != files:
        changed = sorted(k for k in set(files) | set(data.get("identity") or {})
                         if files.get(k) != (data.get("identity") or {}).get(k))
        return None, f"changed since measured: {', '.join(changed)}"
    return data, ""


def _write(path: Path, data: dict) -> None:
    """Replace the record whole: a reader never sees a half-written decision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def _summary(data: dict, reason: str) -> dict:
    return {"choice": data.get("choice"), "measured_at": data.get("measured_at"),
            "native_us_per_token": (data.get("native") or {}).get("us_per_token"),
            "winner_us_per_token": (data.get("winner") or {}).get("us_per_token"),
            "hardware_signature": data.get("hardware_signature"),
            "retired_at": datetime.now(UTC).isoformat(), "reason": reason}


def save(path: Path, decision: dict, *, host: dict, files: dict) -> None:
    """Record a measured decision, keeping the one it replaces in the history."""
    previous = _read(path) or {}
    history = list(previous.get("history") or [])
    if previous.get("choice") in CHOICES:
        history.append(_summary(previous, "re-measured"))
    _write(path, {
        "version": VERSION,
        "choice": decision["choice"],
        "native_cmd": decision["native_cmd"],
        "native": decision["native"],
        "winner": decision["winner"],
        "dflash2": decision.get("dflash2", ""),
        "hardware_signature": host["hardware_signature"],
        "power": host["power"],
        "thermal": host["thermal"],
        "identity": files,
        "measured_at": datetime.now(UTC).isoformat(),
        "history": history[-HISTORY:],
    })


def retire(path: Path, reason: str) -> None:
    """Roll a decision back: keep it in the history with the reason, replay nothing."""
    previous = _read(path)
    if previous is None or previous.get("choice") not in CHOICES:
        return
    history = [*(previous.get("history") or []), _summary(previous, reason)][-HISTORY:]
    _write(path, {"version": VERSION, "choice": None, "history": history})


def measured_elsewhere(root: Path, signature: str) -> int:
    """How many recorded decisions under `root` were measured on other hardware."""
    records = (_read(path) for path in sorted(Path(root).glob("conductor-*.json")))
    return sum(1 for r in records if r and r.get("choice") in CHOICES and r.get("hardware_signature") != signature)


def same_tokens(reference: dict, measured) -> bool:
    """Token-identical: the same IDs and the same sampled outputs, never a near match."""
    return (isinstance(measured, dict) and bool(reference.get("ids")) and reference["ids"] == measured.get("ids")
            and [(s["tokens"], s["text"]) for s in reference["samples"]]
            == [(s["tokens"], s["text"]) for s in measured.get("samples") or []])


def regressed(record: dict, measured: dict) -> bool:
    return measured["us_per_token"] > record["winner"]["us_per_token"] * (1 + REGRESSION_TOLERANCE)
