"""LayerSplice: per-layer/per-component heterogeneous engine swapping."""

from .mailbox import (
    ABI_VERSION,
    MAGIC,
    ChannelReader,
    ChannelWriter,
    DTYPE_U32,
    FLAG_END_OF_SESSION,
    FLAG_EXPORT_KV,
    FLAG_SEND_LOGITS,
    channel_path,
    destroy,
    session_dir,
)
from .planner import PlanResult, Stage, emit_plan, parity_ok, plan_split, plan_stages, solve

__all__ = [
    "ABI_VERSION",
    "MAGIC",
    "ChannelReader",
    "ChannelWriter",
    "channel_path",
    "destroy",
    "session_dir",
    "DTYPE_U32",
    "FLAG_END_OF_SESSION",
    "FLAG_EXPORT_KV",
    "FLAG_SEND_LOGITS",
    "PlanResult",
    "Stage",
    "emit_plan",
    "parity_ok",
    "plan_split",
    "plan_stages",
    "solve",
]
