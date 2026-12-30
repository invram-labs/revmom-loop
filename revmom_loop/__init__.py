"""RevMomLoop: Exact O(1)-activation-memory full-depth backpropagation for Looped Transformers."""

from .revmom import (
    ANCHOR_EVERY,
    BETA_MAX,
    BETA_MIN,
    FullAttnSubBlock,
    FullSwiGLUSubBlock,
    HalfWidthRevNetStepFn,
    LoopedTransformerLM,
    RMSNorm,
    RevMomLoopFn,
    RevMomLoopedBlock,
    SharedTransformerBlock,
    WideSwiGLUSubBlock,
    apply_seq_rope,
    build_std_rope,
    compute_step_f,
    revmom_forward_reference,
)

__version__ = "0.2.0"

__all__ = [
    "ANCHOR_EVERY",
    "BETA_MAX",
    "BETA_MIN",
    "FullAttnSubBlock",
    "FullSwiGLUSubBlock",
    "HalfWidthRevNetStepFn",
    "LoopedTransformerLM",
    "RMSNorm",
    "RevMomLoopFn",
    "RevMomLoopedBlock",
    "SharedTransformerBlock",
    "WideSwiGLUSubBlock",
    "apply_seq_rope",
    "build_std_rope",
    "compute_step_f",
    "revmom_forward_reference",
]
