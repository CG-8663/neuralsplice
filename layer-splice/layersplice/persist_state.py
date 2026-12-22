"""Default-on per-box state persistence for Neural Reflex and Neural
Conductor.

Both controllers relearn from scratch on every restart unless their state
is checkpointed. This module owns the shared conventions:

- State root: ``$SPLICE_STATE_DIR``, else ``$XDG_STATE_HOME/neuralsplice``,
  else ``~/.local/state/neuralsplice``.
- Every artifact is keyed by a fingerprint of the hardware identity plus
  the model/route identity, so one box serving several models keeps
  independent bandit state and a copied home directory cannot leak one
  machine's priors onto another.
- Opt-out: ``SPLICE_NO_PERSIST=1`` (or ``--no-persist-state`` on the
  command line). An explicit path flag always wins over the default.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

_TRUE = {"1", "true", "yes", "on"}


def persist_disabled(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("SPLICE_NO_PERSIST", "")).strip().lower() in _TRUE


def state_root(env: dict | None = None) -> Path:
    env = os.environ if env is None else env
    override = env.get("SPLICE_STATE_DIR")
    if override:
        return Path(override)
    xdg = env.get("XDG_STATE_HOME")
    if xdg:
        return Path(xdg) / "neuralsplice"
    return Path.home() / ".local" / "state" / "neuralsplice"


def _machine_id() -> str:
    """Stable per-box identity. /etc/machine-id where it exists; the
    kernel hostname + arch is the portable fallback."""
    try:
        mid = Path("/etc/machine-id").read_text().strip()
        if mid:
            return mid
    except OSError:
        pass
    return f"{platform.node()}:{platform.machine()}"


def fingerprint(*parts: object) -> str:
    """Short stable key over hardware identity plus caller-supplied
    model/route identity parts."""
    blob = json.dumps([_machine_id(), *parts], sort_keys=True,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def reflex_state_path(p, route, args, env: dict | None = None, policy: str = "online") -> Path:
    """Neural Reflex policy checkpoint, keyed by box + model + route so a
    draft/alt-target change starts clean. Each policy keeps its own file."""
    parts = [
        getattr(p, "arch", ""), getattr(p, "fmt", ""),
        round(getattr(p, "params_total", 0.0), 3),
        round(getattr(p, "params_active", 0.0), 3),
        bool(getattr(p, "is_moe", False)),
        getattr(p, "size_bytes", 0), getattr(p, "tokenizer_fp", ""),
        getattr(route, "engine", ""), getattr(route, "mode", ""),
        getattr(route, "spec_k", 0),
        getattr(args, "draft", "") or "",
        getattr(args, "alt_target", "") or "",
        getattr(args, "hot_experts", 0) or 0,
    ]
    if policy == "online":
        return state_root(env) / f"reflex-{fingerprint(*parts)}.json"
    # Round costs depend on the draft model actually used and on the depth cap (a cap of
    # three keeps the VERIFY shape fixed), so either one changing starts a clean table.
    parts += [getattr(route, "draft_model", "") or "", getattr(args, "meta_max_k", None)]
    return state_root(env) / f"reflex-{policy}-{fingerprint(*parts)}.json"


def hardware_profile_path(p, args, env: dict | None = None) -> Path:
    """Cached `splice-core profile` output for this box + model."""
    parts = [
        getattr(p, "arch", ""), getattr(p, "fmt", ""),
        round(getattr(p, "params_total", 0.0), 3),
        getattr(p, "size_bytes", 0), getattr(p, "tokenizer_fp", ""),
    ]
    return state_root(env) / f"hwprofile-{fingerprint(*parts)}.json"


def admission_path(p, route, args, env: dict | None = None) -> Path:
    """The Neural Conductor's measured launch decision for this box + model +
    serve configuration: which arm serves, and the reference it was verified
    against. Every flag that changes an arm is part of the key."""
    parts = [
        os.path.realpath(getattr(args, "model", "") or ""),
        getattr(p, "arch", ""), getattr(p, "size_bytes", 0), getattr(p, "tokenizer_fp", ""),
        getattr(route, "engine", ""), getattr(route, "mode", ""), getattr(route, "spec_k", 0),
        *(getattr(args, name, None) for name in (
            "metacontroller", "meta_max_k", "spec_k", "draft", "draft_spec", "draft_model",
            "draft_candidate", "alt_target", "hot_experts", "n_ctx", "splice_only")),
    ]
    kv_parts = [
        getattr(args, "kv_int8", False),
        getattr(args, "kv", "") or "",
        getattr(args, "cache_type_k", "") or "",
        getattr(args, "cache_type_v", "") or "",
    ]
    if any(kv_parts):
        parts.extend(kv_parts)
    return state_root(env) / f"conductor-{fingerprint(*parts)}.json"


def host_profile_path(env: dict | None = None) -> Path:
    """Measured RAM/storage bandwidth and power mode for this box.

    Keyed by the box alone, unlike the component profile above: a machine's
    memory and storage speed do not depend on the model it serves, so one
    profile serves every model on the host.
    """
    return state_root(env) / f"hostprofile-{fingerprint()}.json"
