"""Tests for architecture-weighted GSQ whole-model runtime estimates."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from integration.gsq_eta import GSQArchitectureETA


def make_profiles(moe_layers: int = 30, dense_layers: int = 0) -> list[dict]:
    profiles = []
    for index in range(moe_layers + dense_layers):
        is_moe = index < moe_layers
        profiles.append({
            "index": index,
            "kind": "moe" if is_moe else "dense",
            "experts": 128 if is_moe else 0,
            "expert_work_units": 3 * 2816 * 704,
            "has_dense_branch": True,
        })
    return profiles


class GSQArchitectureETATests(unittest.TestCase):
    def test_counts_the_actual_gemma4_expert_workload(self) -> None:
        eta = GSQArchitectureETA(make_profiles())
        self.assertEqual(eta.total_layers, 30)
        self.assertEqual(eta.total_moe_layers, 30)
        self.assertEqual(eta.total_experts, 3840)

    def test_estimate_includes_remaining_experts_and_measured_layer_phases(self) -> None:
        eta = GSQArchitectureETA(make_profiles(moe_layers=3))
        with patch("integration.gsq_eta.monotonic", side_effect=[100.0, 111.0]):
            eta.begin_layer(0)
            eta.record_setup(0, 5.0)
            eta.record_dense_train(0, 1.0)
            eta.record_expert(0, 0, 2.0)

            active = eta.estimate(0)
            self.assertIsNotNone(active)
            self.assertEqual(active["completed_experts"], 1)
            self.assertEqual(active["remaining_expert_seconds"], 766.0)
            self.assertEqual(active["remaining_setup_seconds"], 10.0)
            self.assertEqual(active["remaining_dense_seconds"], 2.0)
            self.assertTrue(active["provisional"])

            finished = eta.finish_layer(0)

        self.assertEqual(finished["remaining_layer_overhead_seconds"], 6.0)
        self.assertEqual(finished["remaining_expert_seconds"], 766.0)

    def test_expert_projection_dimensions_weight_future_work(self) -> None:
        profiles = make_profiles(moe_layers=2)
        profiles[1]["expert_work_units"] *= 2
        eta = GSQArchitectureETA(profiles)
        eta.record_expert(0, 0, 2.0)

        estimate = eta.estimate(0)
        self.assertIsNotNone(estimate)
        self.assertEqual(estimate["remaining_expert_seconds"], 766.0)

    def test_begin_layer_marks_prior_resume_layers_completed(self) -> None:
        eta = GSQArchitectureETA(make_profiles(moe_layers=4))
        with patch("integration.gsq_eta.monotonic", return_value=100.0):
            eta.begin_layer(2)
        self.assertEqual(len(eta.completed_experts), 256)
        self.assertEqual(eta.completed_layers, {0, 1})

    def test_dense_layers_are_counted_without_inventing_experts(self) -> None:
        eta = GSQArchitectureETA(make_profiles(moe_layers=2, dense_layers=2))
        self.assertEqual(eta.total_layers, 4)
        self.assertEqual(eta.total_moe_layers, 2)
        self.assertEqual(eta.total_experts, 256)

    def test_duplicate_expert_completion_is_ignored(self) -> None:
        eta = GSQArchitectureETA(make_profiles(moe_layers=1))
        eta.record_expert(0, 0, 2.0)
        eta.record_expert(0, 0, 3.0)

        self.assertEqual(len(eta.completed_experts), 1)
        self.assertEqual(eta.expert_samples, [(3 * 2816 * 704, 2.0)])

    def test_estimate_is_unavailable_until_real_expert_timing_exists(self) -> None:
        eta = GSQArchitectureETA(make_profiles(moe_layers=1))
        self.assertIsNone(eta.estimate(0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
