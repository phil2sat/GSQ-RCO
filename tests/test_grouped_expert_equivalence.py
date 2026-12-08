"""Hardware equivalence tests for the grouped Gemma expert GEMM path.

Run on the target ROCm/CUDA device with:
    GSQ_RUN_GROUPED_EQUIVALENCE=1 python -m unittest discover -s tests -p test_grouped_expert_equivalence.py -v

The test deliberately uses BF16 and compares the patched production method against
its existing per-expert fallback. It does not enable profiling or modify training.
"""

from __future__ import annotations

import ast
import json
import os
import time
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from integration.fp32_gsq_patch import (
    patch_gemma_expert_moe_timing,
    patch_gemma_sparse_expert_mse,
)


ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
ATOL = float(os.environ.get("GSQ_EQUIVALENCE_ATOL", "0.05"))
RTOL = float(os.environ.get("GSQ_EQUIVALENCE_RTOL", "0.05"))
NUM_EXPERTS = 8
HIDDEN_SIZE = 128
INTERMEDIATE_SIZE = 256
TOP_K = 2


class _Router:
    def __init__(self, indices: torch.Tensor, weights: torch.Tensor):
        self.indices = indices
        self.weights = weights

    def __call__(self, hidden_states: torch.Tensor):
        return None, self.weights, self.indices


class _ExpertBlock:
    def __init__(self, device: torch.device, generator: torch.Generator):
        self.gate_up_proj = torch.nn.Parameter(
            torch.randn(
                NUM_EXPERTS,
                2 * INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
                device=device,
                dtype=DTYPE,
                generator=generator,
            )
            * 0.08
        )
        self.down_proj = torch.nn.Parameter(
            torch.randn(
                NUM_EXPERTS,
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
                device=device,
                dtype=DTYPE,
                generator=generator,
            )
            * 0.08
        )
        self.act_fn = F.silu


class _Layer:
    def __init__(
        self,
        device: torch.device,
        indices: torch.Tensor,
        weights: torch.Tensor,
        generator: torch.Generator,
    ):
        self.experts = _ExpertBlock(device, generator)
        self.router = _Router(indices, weights)
        self.pre_feedforward_layernorm_2 = lambda value: value
        self.post_feedforward_layernorm_2 = lambda value: value


class _Harness:
    _weight = staticmethod(
        lambda weights, name, fallback: (
            fallback if weights is None or name not in weights else weights[name]
        )
    )

    def __init__(self, layer: _Layer):
        self.layer = layer
        self.current_layer_idx = 0
        self.fused_expert_intermediate_size = INTERMEDIATE_SIZE

    def get_current_layer(self):
        return "model.layers.0"

    def get_layer_module(self, _index):
        return self.layer


def _load_production_expert_method():
    source = (ROOT / "integration" / "gsq_gemma4_a4b.py").read_text(
        encoding="utf-8"
    )
    source = patch_gemma_sparse_expert_mse(source)
    source = patch_gemma_expert_moe_timing(source)
    module = ast.parse(source)
    wrapper = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "Gemma4A4BWrapper"
    )
    method = next(
        node
        for node in wrapper.body
        if isinstance(node, ast.FunctionDef) and node.name == "_expert_moe"
    )
    isolated = ast.Module(body=[method], type_ignores=[])
    namespace = {"torch": torch, "F": F, "os": os, "time": time}
    exec(compile(isolated, "<patched-_expert_moe>", "exec"), namespace)
    return namespace["_expert_moe"]


def _make_route_case(token_count: int, seed: int):
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)
    scores = torch.rand(
        token_count, NUM_EXPERTS, device=DEVICE, generator=generator
    )
    indices = scores.topk(TOP_K, dim=-1).indices
    route_scores = torch.rand(
        token_count, TOP_K, device=DEVICE, generator=generator
    )
    weights = route_scores / route_scores.sum(dim=-1, keepdim=True)
    return indices, weights.to(DTYPE), generator


def _make_weights(generator: torch.Generator):
    result = {}
    for expert_id in range(NUM_EXPERTS):
        prefix = f"model.layers.0.experts.{expert_id}"
        result[f"{prefix}.gate_proj"] = torch.nn.Parameter(
            torch.randn(
                INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
                device=DEVICE,
                dtype=DTYPE,
                generator=generator,
            )
            * 0.08
        )
        result[f"{prefix}.up_proj"] = torch.nn.Parameter(
            torch.randn(
                INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
                device=DEVICE,
                dtype=DTYPE,
                generator=generator,
            )
            * 0.08
        )
        result[f"{prefix}.down_proj"] = torch.nn.Parameter(
            torch.randn(
                HIDDEN_SIZE,
                INTERMEDIATE_SIZE,
                device=DEVICE,
                dtype=DTYPE,
                generator=generator,
            )
            * 0.08
        )
    return result


def _make_harness(indices, route_weights, generator):
    layer = _Layer(DEVICE, indices, route_weights, generator)
    return _Harness(layer)


def _flatten_gradients(parameters, names):
    return torch.cat(
        [
            (
                parameters[name].grad
                if parameters[name].grad is not None
                else torch.zeros_like(parameters[name])
            ).reshape(-1)
            for name in names
        ]
    )


def _metrics(reference: torch.Tensor, candidate: torch.Tensor):
    left = reference.detach().float()
    right = candidate.detach().float()
    difference = (left - right).abs()
    denominator = left.abs().clamp_min(1.0e-6)
    cosine = F.cosine_similarity(left.reshape(1, -1), right.reshape(1, -1))
    values = torch.stack(
        (
            difference.max(),
            difference.mean(),
            (difference / denominator).max(),
            cosine.reshape(()),
            (~torch.isfinite(right)).sum().float(),
        )
    ).detach().cpu().tolist()
    return {
        "max_abs_diff": values[0],
        "mean_abs_diff": values[1],
        "max_rel_diff": values[2],
        "cosine_similarity": values[3],
        "nan_count": int(values[4]),
    }


def _assert_close(testcase, label, reference, candidate):
    values = _metrics(reference, candidate)
    print(f"[GSQ_EQUIVALENCE] {label} {json.dumps(values, sort_keys=True)}")
    testcase.assertEqual(values["nan_count"], 0, f"{label} produced NaN/Inf")
    testcase.assertTrue(
        torch.allclose(reference.float(), candidate.float(), atol=ATOL, rtol=RTOL),
        f"{label} exceeds tolerance: {values}; atol={ATOL}, rtol={RTOL}",
    )
    return values


class GroupedExpertEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (ROOT / "integration" / "gsq_gemma4_a4b.py").read_text(
            encoding="utf-8"
        )
        source = patch_gemma_sparse_expert_mse(source)
        source = patch_gemma_expert_moe_timing(source)
        module = ast.parse(source)
        wrapper = next(
            node
            for node in module.body
            if isinstance(node, ast.ClassDef)
            and node.name == "Gemma4A4BWrapper"
        )
        method = next(
            node
            for node in wrapper.body
            if isinstance(node, ast.FunctionDef) and node.name == "_expert_moe"
        )
        cls.production_method_source = ast.unparse(method)
        cls.expert_method = _load_production_expert_method()

    def test_production_method_contains_both_execution_paths(self):
        self.assertIn("torch.bmm(", self.production_method_source)
        self.assertIn("GSQ_GROUPED_EXPERT_GEMM", self.production_method_source)
        self.assertIn("grouped_expert_gemm", self.production_method_source)
        self.assertIn("else:", self.production_method_source)
        self.assertIn("F.linear(x, gate_weight)", self.production_method_source)

    @unittest.skipUnless(
        os.environ.get("GSQ_RUN_GROUPED_EQUIVALENCE") == "1",
        "Set GSQ_RUN_GROUPED_EQUIVALENCE=1 to run the real-device BF16 test.",
    )
    def test_forward_backward_and_ten_optimizer_steps(self):
        if not torch.cuda.is_available():
            self.fail("A CUDA/HIP device is required for grouped GEMM equivalence.")
        original_flag = os.environ.get("GSQ_GROUPED_EXPERT_GEMM")
        original_timing = os.environ.get("GSQ_STEP_TIMING")
        try:
            os.environ["GSQ_STEP_TIMING"] = "0"
            self._run_equivalence_suite()
        finally:
            if original_flag is None:
                os.environ.pop("GSQ_GROUPED_EXPERT_GEMM", None)
            else:
                os.environ["GSQ_GROUPED_EXPERT_GEMM"] = original_flag
            if original_timing is None:
                os.environ.pop("GSQ_STEP_TIMING", None)
            else:
                os.environ["GSQ_STEP_TIMING"] = original_timing

    def _run_equivalence_suite(self):
        for token_count, seed in ((37, 1701), (64, 1702), (19, 1703)):
            with self.subTest(token_count=token_count, seed=seed):
                self._compare_forward_backward(token_count, seed)
                self._compare_training_steps(token_count, seed + 100)

    def _compare_forward_backward(self, token_count, seed):
        indices, route_weights, generator = _make_route_case(token_count, seed)
        reference_generator = torch.Generator(device=DEVICE)
        reference_generator.manual_seed(seed + 5000)
        grouped_generator = torch.Generator(device=DEVICE)
        grouped_generator.manual_seed(seed + 5000)

        reference_harness = _make_harness(indices, route_weights, reference_generator)
        grouped_harness = _make_harness(indices, route_weights, grouped_generator)
        reference_weights = _make_weights(generator)
        grouped_weights = {
            name: torch.nn.Parameter(value.detach().clone())
            for name, value in reference_weights.items()
        }
        input_generator = torch.Generator(device=DEVICE)
        input_generator.manual_seed(seed + 9000)
        input_value = (
            torch.randn(
                token_count,
                HIDDEN_SIZE,
                device=DEVICE,
                dtype=DTYPE,
                generator=input_generator,
            )
            * 0.2
        )
        reference_input = input_value.detach().clone().requires_grad_(True)
        grouped_input = input_value.detach().clone().requires_grad_(True)
        grad_generator = torch.Generator(device=DEVICE)
        grad_generator.manual_seed(seed + 12000)
        output_gradient = torch.randn(
            token_count,
            HIDDEN_SIZE,
            device=DEVICE,
            dtype=DTYPE,
            generator=grad_generator,
        )

        os.environ["GSQ_GROUPED_EXPERT_GEMM"] = "0"
        reference_output = type(self).expert_method(
            reference_harness, reference_harness.layer, reference_input, reference_weights
        )
        os.environ["GSQ_GROUPED_EXPERT_GEMM"] = "1"
        grouped_output = type(self).expert_method(
            grouped_harness, grouped_harness.layer, grouped_input, grouped_weights
        )
        _assert_close(self, f"forward/tokens={token_count}", reference_output, grouped_output)

        (reference_output * output_gradient).sum().backward()
        (grouped_output * output_gradient).sum().backward()
        _assert_close(
            self, f"input-gradient/tokens={token_count}",
            reference_input.grad, grouped_input.grad
        )
        names = sorted(reference_weights)
        reference_gradients = _flatten_gradients(reference_weights, names)
        grouped_gradients = _flatten_gradients(grouped_weights, names)
        _assert_close(
            self, f"all-weight-gradients/tokens={token_count}",
            reference_gradients, grouped_gradients
        )

    def _compare_training_steps(self, token_count, seed):
        indices, route_weights, generator = _make_route_case(token_count, seed)
        reference_generator = torch.Generator(device=DEVICE)
        reference_generator.manual_seed(seed + 5000)
        grouped_generator = torch.Generator(device=DEVICE)
        grouped_generator.manual_seed(seed + 5000)
        reference_harness = _make_harness(indices, route_weights, reference_generator)
        grouped_harness = _make_harness(indices, route_weights, grouped_generator)
        initial_weights = _make_weights(generator)
        reference_weights = {
            name: torch.nn.Parameter(value.detach().clone())
            for name, value in initial_weights.items()
        }
        grouped_weights = {
            name: torch.nn.Parameter(value.detach().clone())
            for name, value in initial_weights.items()
        }
        reference_optimizer = torch.optim.SGD(reference_weights.values(), lr=1.0e-3)
        grouped_optimizer = torch.optim.SGD(grouped_weights.values(), lr=1.0e-3)

        input_generator = torch.Generator(device=DEVICE)
        input_generator.manual_seed(seed + 9000)
        batches = [
            torch.randn(
                token_count,
                HIDDEN_SIZE,
                device=DEVICE,
                dtype=DTYPE,
                generator=input_generator,
            ) * 0.2
            for _ in range(10)
        ]

        for step, batch in enumerate(batches, start=1):
            reference_optimizer.zero_grad(set_to_none=True)
            grouped_optimizer.zero_grad(set_to_none=True)

            os.environ["GSQ_GROUPED_EXPERT_GEMM"] = "0"
            reference_output = type(self).expert_method(
                reference_harness,
                reference_harness.layer,
                batch.detach().clone(),
                reference_weights,
            )
            os.environ["GSQ_GROUPED_EXPERT_GEMM"] = "1"
            grouped_output = type(self).expert_method(
                grouped_harness,
                grouped_harness.layer,
                batch.detach().clone(),
                grouped_weights,
            )
            _assert_close(
                self, f"training-forward/step={step}/tokens={token_count}",
                reference_output, grouped_output
            )

            reference_loss = reference_output.float().square().mean()
            grouped_loss = grouped_output.float().square().mean()
            reference_loss.backward()
            grouped_loss.backward()
            names = sorted(reference_weights)
            reference_gradients = _flatten_gradients(reference_weights, names)
            grouped_gradients = _flatten_gradients(grouped_weights, names)
            _assert_close(
                self, f"training-gradients/step={step}",
                reference_gradients, grouped_gradients
            )

            reference_optimizer.step()
            grouped_optimizer.step()
            reference_parameters = torch.cat(
                [reference_weights[name].detach().reshape(-1) for name in names]
            )
            grouped_parameters = torch.cat(
                [grouped_weights[name].detach().reshape(-1) for name in names]
            )
            _assert_close(
                self, f"training-parameters/step={step}",
                reference_parameters, grouped_parameters
            )


if __name__ == "__main__":
    unittest.main()
