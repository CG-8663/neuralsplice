"""spec-fabric: cross-engine asymmetric speculative decoding."""

from .adapters import (
    DraftEngine,
    LlamaCppDraft,
    LlamaCppVerifyGreedy,
    LocalReferenceDraft,
    LocalReferenceVerify,
    VerifyEngine,
    make_verdict,
)
from .protocol import (
    MAX_STEP_BYTES,
    VERSION,
    DraftStep,
    ProtocolError,
    VerifyVerdict,
    VocabFingerprint,
    decode_draft_step,
    decode_verify_verdict,
    encode_draft_step,
    encode_verify_verdict,
)
from .sampling import (
    acceptance_rate,
    emitted_tokens,
    residual_dist,
    sample_from,
    verify_greedy,
    verify_sampled,
)
from .spec_tree import (
    PrunedTree,
    TreeCost,
    TreeNode,
    TreePrunedDraft,
    build_spec_tree,
)
from .verify_server import DraftClient, VerifyServer

__all__ = [
    "MAX_STEP_BYTES",
    "VERSION",
    "DraftClient",
    "DraftEngine",
    "DraftStep",
    "LlamaCppDraft",
    "LlamaCppVerifyGreedy",
    "LocalReferenceDraft",
    "LocalReferenceVerify",
    "ProtocolError",
    "PrunedTree",
    "TreeCost",
    "TreeNode",
    "TreePrunedDraft",
    "build_spec_tree",
    "VerifyEngine",
    "VerifyServer",
    "VerifyVerdict",
    "VocabFingerprint",
    "acceptance_rate",
    "decode_draft_step",
    "decode_verify_verdict",
    "emitted_tokens",
    "encode_draft_step",
    "encode_verify_verdict",
    "make_verdict",
    "residual_dist",
    "sample_from",
    "verify_greedy",
    "verify_sampled",
]
