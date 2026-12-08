"""Fixed native-GGUF candidate profiles and the production size budget."""

from __future__ import annotations

# The target is an internal production constraint, not a run.sh option.
TARGET_GGUF_SIZE_MIB = 13_760
TARGET_GGUF_SIZE_BYTES = TARGET_GGUF_SIZE_MIB * 1024 * 1024
TARGET_AVERAGE_BPW = 4.5

# Keep all qtypes which the installed llama.cpp Python quantizer implements and
# whose block size divides a tensor's input dimension. Shape-incompatible types
# are omitted per tensor, not padded or silently substituted.
DENSE_GGUF_QTYPES = (
    "IQ4_XS",
    "Q4_K",
    "Q4_0",
    "Q5_K",
    "Q5_0",
    "Q6_K",
    "Q8_0",
    "BF16",
    "F32",
)

EXPERT_GGUF_QTYPES = (
    "Q1_0",
    "Q2_0",
    "Q2_K",
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "Q3_K",
    "IQ3_XXS",
    "IQ3_S",
    "IQ4_XS",
    "Q4_K",
    "Q4_0",
    "Q5_K",
    "Q5_0",
    "Q6_K",
    "Q8_0",
    "BF16",
    "F32",
)

# These tensors carry routing/control information and remain at the precision
# selected by the official Gemma 4 converter. They are not RCO search variables.
FIXED_GGUF_TENSOR_PARTS = (
    "ffn_gate_inp",
    "ffn_gate_inp_shexp",
    "ffn_down_shexp",
    "ffn_gate_shexp",
    "ffn_up_shexp",
)
