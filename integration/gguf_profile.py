"""Fixed native-GGUF candidate profiles and the internal production budget."""

from __future__ import annotations

# Internal production target. It is deliberately not exposed as a CLI option.
TARGET_GGUF_SIZE_MIB = 13_760
TARGET_GGUF_SIZE_BYTES = TARGET_GGUF_SIZE_MIB * 1024 * 1024
TARGET_AVERAGE_BPW = 4.5

# Candidate types mirror the ISTA per-tensor GGUF search. The GGUF block-size
# check in gguf_candidates.py removes formats incompatible with each tensor.
DENSE_GGUF_QTYPES = (
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_S",
    "IQ4_XS",
    "Q2_K",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_0",
    "BF16",
    "F32",
)

EXPERT_GATE_UP_GGUF_QTYPES = (
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_S",
    "Q2_K",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_0",
    "BF16",
    "F32",
)

# Gemma 4 A4B down-projection input width is 704. Native 256-value IQ/K
# blocks are therefore shape-incompatible and are filtered; 32/64-value
# formats remain valid. Qwen's 512/256 shape profile must not be copied blindly.
EXPERT_DOWN_GGUF_QTYPES = (
    "Q2_0",
    "Q3_0",
    "Q4_0",
    "Q5_0",
    "IQ4_NL",
    "Q8_0",
    "BF16",
    "F32",
)

# Router logits and router control scales are fixed-format tensors, not RCO
# search variables. Shared-expert projections remain searchable dense tensors.
FIXED_GGUF_TENSOR_PARTS = (
    "ffn_gate_inp",
)
