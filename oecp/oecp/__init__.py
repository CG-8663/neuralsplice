"""OECP-1: Open Engine Composition Protocol reference implementation.

Level 0 discovery adapter (`oecp-adapter`), conformance CLI (`oecp-verify`),
canonical error model (`oecp.errors`), binary UDS transport (`oecp.uds_bin`),
and non-coherent shared-memory transport (`oecp.cxl_shm`) for docs/standard/SPEC.md.
"""

OECP_VERSION = "1.0"
OECP_ABI_VERSION = 1
OECP_VOCAB_PROBE_V1 = "oecp tokenizer probe 0123456789 Αθήνα 東京 🚀\n\t"

from .errors import (  # noqa: E402
    OECP_ERR_BUSY,
    OECP_ERR_CAPACITY,
    OECP_ERR_CARRIER_MISMATCH,
    OECP_ERR_EXACTNESS_LIMIT,
    OECP_ERR_INTEGRITY,
    OECP_ERR_INTERNAL,
    OECP_ERR_INVALID_ARG,
    OECP_ERR_ROLLBACK_RANGE,
    OECP_ERR_STATE_FORMAT,
    OECP_ERR_UNSUPPORTED,
    OECP_ERR_VOCAB_MISMATCH,
    OECP_OK,
    OecpError,
    OecpStatus,
)

__all__ = [
    "OECP_ABI_VERSION",
    "OECP_ERR_BUSY",
    "OECP_ERR_CAPACITY",
    "OECP_ERR_CARRIER_MISMATCH",
    "OECP_ERR_EXACTNESS_LIMIT",
    "OECP_ERR_INTEGRITY",
    "OECP_ERR_INTERNAL",
    "OECP_ERR_INVALID_ARG",
    "OECP_ERR_ROLLBACK_RANGE",
    "OECP_ERR_STATE_FORMAT",
    "OECP_ERR_UNSUPPORTED",
    "OECP_ERR_VOCAB_MISMATCH",
    "OECP_OK",
    "OECP_VERSION",
    "OECP_VOCAB_PROBE_V1",
    "OecpError",
    "OecpStatus",
]
