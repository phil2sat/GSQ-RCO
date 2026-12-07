"""Round-to-nearest quantization for RCO modules with zero calibration tokens.

The returned tensors use the same qweight/scale/zero layout as upstream FastOBQ,
so the existing QLinear, qparams sidecars, search database, and checkpoint
builders can consume them without a format conversion.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class ZeroTokenRTNHandle:
    """FastOBQ-compatible handle that quantizes weights without activations."""

    def __init__(self, fastobq_handle) -> None:
        self._handle = fastobq_handle
        sample_count = int(getattr(fastobq_handle, "num_samples", 0))
        if sample_count != 0:
            raise ValueError(
                "RTN fallback is only valid for a handle with zero calibration samples."
            )
        if bool(getattr(fastobq_handle, "act_order", False)):
            raise ValueError(
                "RTN fallback cannot use activation ordering without calibration data."
            )
        if not isinstance(fastobq_handle.layer, nn.Linear):
            raise TypeError("Zero-token RTN fallback currently supports nn.Linear only.")

    def __getattr__(self, name):
        return getattr(self._handle, name)

    @torch.no_grad()
    def quantize(
        self, bitwidth_options: List[int]
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor], Optional[torch.Tensor]]:
        """Quantize each input group independently using the configured RCO grids."""
        weight = self._handle.layer.weight.detach().float()
        if weight.ndim != 2:
            raise ValueError(f"Expected a matrix weight, got shape {tuple(weight.shape)}.")

        d_row, d_col = weight.shape
        if d_row != self._handle.d_row or d_col != self._handle.d_col:
            raise RuntimeError("FastOBQ handle dimensions do not match the live layer weight.")

        group_size = int(self._handle.group_size or d_col)
        if group_size < 1 or d_col % group_size:
            raise ValueError(
                f"RTN group size {group_size} must divide input width {d_col}."
            )
        num_groups = d_col // group_size
        device = weight.device
        output_dtype = self._handle.W_dtype

        qweight_dict: Dict[int, torch.Tensor] = {}
        scale_dict: Dict[int, torch.Tensor] = {}
        zero_dict: Dict[int, torch.Tensor] = {}

        for bits in bitwidth_options:
            if bits not in self._handle.quantizer_dict:
                raise KeyError(f"No configured RCO quantizer exists for {bits} bits.")

            quantizer = self._handle.quantizer_dict[bits]
            maxq = int(quantizer.maxq.item())
            qweight = torch.empty((d_row, d_col), device=device, dtype=torch.uint8)
            scales = torch.empty(
                (d_row, num_groups), device=device, dtype=output_dtype
            )
            zeros = torch.empty_like(scales)

            for group_id in range(num_groups):
                start = group_id * group_size
                stop = start + group_size
                weight_group = weight[:, start:stop]

                # Match FastOBQ's per-channel parameter fitting on FP32 weights.
                quantizer.find_params(weight_group, weight=True)
                quantized = quantizer.quantize(weight_group)
                quantized = quantized.round().clamp_(0, maxq)

                qweight[:, start:stop].copy_(quantized.to(torch.uint8))
                scales[:, group_id].copy_(quantizer.scale.reshape(-1).to(output_dtype))
                zeros[:, group_id].copy_(quantizer.zero.reshape(-1).to(output_dtype))

            if not torch.isfinite(scales.float()).all():
                raise FloatingPointError(f"RTN produced non-finite scales for {bits}-bit weights.")
            if not torch.isfinite(zeros.float()).all():
                raise FloatingPointError(f"RTN produced non-finite zero points for {bits}-bit weights.")
            if torch.any(scales <= 0):
                raise FloatingPointError(f"RTN produced non-positive scales for {bits}-bit weights.")

            qweight_dict[bits] = qweight
            scale_dict[bits] = scales
            zero_dict[bits] = zeros

        return qweight_dict, scale_dict, zero_dict, None

    def reset(self) -> None:
        """Delegate cleanup to the wrapped FastOBQ handle."""
        self._handle.reset()
