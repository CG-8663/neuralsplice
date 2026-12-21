"""Optional OECP-1 L0 per-model topology (SPEC section 3.1)."""

from typing import Literal, TypedDict


class Parallelism(TypedDict):
    tp_size: int
    vendors: list[str]
    exactness_scope: Literal["engine", "unverified"]


def parse_parallelism(value: object) -> Parallelism:
    """Validate a present descriptor. Absence is distinct from null or TP=1."""
    if not isinstance(value, dict):
        raise ValueError("parallelism must be an object")
    size = value.get("tp_size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("parallelism.tp_size must be a positive integer")
    vendors = value.get("vendors")
    if not isinstance(vendors, list) or not 1 <= len(vendors) <= size:
        raise ValueError("parallelism.vendors must list between one and tp_size vendors")
    if any(not isinstance(v, str) or not v or v != v.strip() for v in vendors):
        raise ValueError("parallelism.vendors must contain nonempty, trimmed strings")
    if len({v.casefold() for v in vendors}) != len(vendors):
        raise ValueError("parallelism.vendors must be distinct")
    scope = value.get("exactness_scope")
    if scope not in ("engine", "unverified"):
        raise ValueError("parallelism.exactness_scope must be engine or unverified")
    return Parallelism(tp_size=size, vendors=list(vendors), exactness_scope=scope)
