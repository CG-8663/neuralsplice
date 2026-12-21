"""Plan files: engine costs, links and modes, inline or read from `bench` and `probe-link` receipts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hccomposer.parity import fingerprint
from hccomposer.planner import EngineCost, LinkCost, Mode, ModelShape, Single, SpecFabric, XKVBridge


def identity_fingerprint(path: Path) -> str:
    return fingerprint(json.loads(path.read_text(encoding="utf-8")))


def _engine(name: str, spec: Mapping[str, Any]) -> EngineCost:
    p0, p1, p2 = spec["prefill_s"]
    d0, d1 = spec["decode_s"]
    basis = spec.get("basis", "given")
    return EngineCost(name, (p0, p1, p2), (d0, d1), basis, spec.get("kv_export_Bps"), spec.get("kv_import_Bps"))


def _entry(config_path: Path, entry: str | Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """A plan entry is inline numbers or the path of a `bench` or `probe-link` receipt, relative to the plan."""
    if not isinstance(entry, str):
        return entry
    return json.loads((config_path.parent / entry).read_text(encoding="utf-8"))[key]


def load_modes(config_path: Path) -> list[tuple[Mode, str | None]]:
    """Every mode in a plan file, with the fingerprint of the identity file a split mode must pass parity under."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    engines = {name: _engine(name, _entry(config_path, e, "engine")) for name, e in config["engines"].items()}
    links = {
        name: LinkCost(name, spec["rtt_s"], spec["Bps"])
        for name, entry in config.get("links", {}).items()
        for spec in [_entry(config_path, entry, "link")]
    }
    modes: list[tuple[Mode, str | None]] = []
    for spec in config["modes"]:
        mode: Mode
        match spec["type"]:
            case "single":
                mode = Single(engines[spec["engine"]])
            case "specfabric":
                mode = SpecFabric(
                    engines[spec["draft"]],
                    engines[spec["target"]],
                    links[spec["link"]],
                    spec["acceptance"],
                    spec["scoring"],
                    round_overhead_s=float(spec.get("round_overhead_s", 0.0)),
                )
            case "xkv":
                mode = XKVBridge(
                    engines[spec["prefill"]],
                    engines[spec["decode"]],
                    links[spec["link"]],
                    ModelShape(**config["model"]),
                    spec["layer_pipelined"],
                    spec["handoff_s"],
                )
            case other:
                raise ValueError(f"unknown mode type {other!r}")
        identity = spec.get("identity")
        modes.append((mode, identity_fingerprint(config_path.parent / identity) if identity else None))
    return modes
