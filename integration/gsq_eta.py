"""Architecture-weighted runtime estimates for GSQ decoder-layer quantization."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean
from time import monotonic
from typing import Any


class GSQArchitectureETA:
    """Estimate remaining GSQ work from measured phases and actual layer structure."""

    def __init__(self, layer_profiles: list[dict[str, Any]]) -> None:
        if not layer_profiles:
            raise ValueError("At least one decoder-layer profile is required.")

        self.profiles = sorted(
            (dict(profile) for profile in layer_profiles),
            key=lambda profile: int(profile["index"]),
        )
        self.by_index = {int(profile["index"]): profile for profile in self.profiles}
        self.total_layers = len(self.profiles)
        self.total_moe_layers = sum(profile["kind"] == "moe" for profile in self.profiles)
        self.total_experts = sum(int(profile.get("experts", 0)) for profile in self.profiles)
        self.completed_experts: set[tuple[int, int]] = set()
        self.expert_samples: list[tuple[float, float]] = []
        self.setup_samples: dict[str, list[float]] = defaultdict(list)
        self.dense_samples: dict[str, list[float]] = defaultdict(list)
        self.overhead_samples: dict[str, list[float]] = defaultdict(list)
        self.layer_components: dict[int, dict[str, float]] = defaultdict(
            lambda: {"setup": 0.0, "dense": 0.0, "experts": 0.0}
        )
        self.layer_started: dict[int, float] = {}
        self.completed_layers: set[int] = set()
        self.started_at: float | None = None

    @staticmethod
    def _average(values: list[float]) -> float | None:
        return fmean(values) if values else None

    def begin_layer(self, layer_index: int) -> None:
        index = int(layer_index)
        if index not in self.by_index:
            raise IndexError(f"Unknown decoder layer: {index}")

        # Earlier layers are already complete or intentionally skipped on resume.
        for profile in self.profiles:
            prior_index = int(profile["index"])
            if prior_index >= index:
                break
            expert_count = int(profile.get("experts", 0))
            for expert_index in range(expert_count):
                self.completed_experts.add((prior_index, expert_index))
            self.completed_layers.add(prior_index)

        self.layer_started[index] = monotonic()
        if self.started_at is None:
            self.started_at = self.layer_started[index]

    def record_setup(self, layer_index: int, seconds: float) -> None:
        index = int(layer_index)
        duration = max(0.0, float(seconds))
        kind = self.by_index[index]["kind"]
        self.layer_components[index]["setup"] = duration
        if duration > 0:
            self.setup_samples[kind].append(duration)

    def record_dense_train(self, layer_index: int, seconds: float) -> None:
        index = int(layer_index)
        duration = max(0.0, float(seconds))
        kind = self.by_index[index]["kind"]
        self.layer_components[index]["dense"] = duration
        if duration > 0:
            self.dense_samples[kind].append(duration)

    def record_expert(self, layer_index: int, expert_index: int, seconds: float) -> None:
        layer = int(layer_index)
        expert = int(expert_index)
        profile = self.by_index[layer]
        expected = int(profile.get("experts", 0))
        if not 0 <= expert < expected:
            raise IndexError(
                f"Expert {expert} is outside layer {layer}'s range 0..{expected - 1}."
            )

        key = (layer, expert)
        if key in self.completed_experts:
            return

        duration = max(0.0, float(seconds))
        units = max(1.0, float(profile.get("expert_work_units", 1.0)))
        self.completed_experts.add(key)
        self.expert_samples.append((units, duration))
        self.layer_components[layer]["experts"] += duration

    def finish_layer(self, layer_index: int) -> dict[str, Any]:
        index = int(layer_index)
        started = self.layer_started.pop(index, None)
        if started is None:
            raise RuntimeError(f"Layer {index} was not started in the ETA tracker.")

        elapsed = max(0.0, monotonic() - started)
        components = self.layer_components[index]
        measured = components["setup"] + components["dense"] + components["experts"]
        overhead = max(0.0, elapsed - measured)
        kind = self.by_index[index]["kind"]
        self.overhead_samples[kind].append(overhead)
        self.completed_layers.add(index)
        return self.estimate(index)

    def estimate(self, current_layer: int) -> dict[str, Any] | None:
        if not self.expert_samples or self.total_experts == 0:
            return None

        total_units = sum(units for units, _ in self.expert_samples)
        total_seconds = sum(seconds for _, seconds in self.expert_samples)
        seconds_per_unit = total_seconds / max(total_units, 1.0)

        remaining_expert_units = 0.0
        completed_experts = len(self.completed_experts)
        for profile in self.profiles:
            layer_index = int(profile["index"])
            expert_count = int(profile.get("experts", 0))
            units = max(1.0, float(profile.get("expert_work_units", 1.0)))
            completed_here = sum(
                1 for item_layer, _ in self.completed_experts
                if item_layer == layer_index
            )
            remaining_expert_units += max(0, expert_count - completed_here) * units

        remaining_expert_seconds = seconds_per_unit * remaining_expert_units
        remaining_setup_seconds = 0.0
        remaining_dense_seconds = 0.0
        remaining_layer_overhead = 0.0
        missing_components: set[str] = set()

        current_index = int(current_layer)
        current_is_active = current_index not in self.completed_layers
        current_profile = self.by_index[current_index]

        if current_is_active:
            current_overhead = self._average(
                self.overhead_samples[current_profile["kind"]]
            )
            if current_overhead is None:
                missing_components.add(f"{current_profile['kind']} layer overhead")
            else:
                remaining_layer_overhead += current_overhead

        for profile in self.profiles:
            index = int(profile["index"])
            if index <= current_index:
                continue

            kind = profile["kind"]
            setup = self._average(self.setup_samples[kind])
            if setup is None:
                missing_components.add(f"{kind} layer setup")
            else:
                remaining_setup_seconds += setup

            if bool(profile.get("has_dense_branch", False)):
                dense = self._average(self.dense_samples[kind])
                if dense is None:
                    missing_components.add(f"{kind} dense-branch training")
                else:
                    remaining_dense_seconds += dense

            overhead = self._average(self.overhead_samples[kind])
            if overhead is None:
                missing_components.add(f"{kind} layer replay and checkpoint overhead")
            else:
                remaining_layer_overhead += overhead

        remaining_seconds = (
            remaining_expert_seconds
            + remaining_setup_seconds
            + remaining_dense_seconds
            + remaining_layer_overhead
        )
        return {
            "remaining_seconds": remaining_seconds,
            "completed_experts": completed_experts,
            "total_experts": self.total_experts,
            "total_layers": self.total_layers,
            "total_moe_layers": self.total_moe_layers,
            "average_expert_seconds": total_seconds / len(self.expert_samples),
            "remaining_expert_seconds": remaining_expert_seconds,
            "remaining_setup_seconds": remaining_setup_seconds,
            "remaining_dense_seconds": remaining_dense_seconds,
            "remaining_layer_overhead_seconds": remaining_layer_overhead,
            "provisional": bool(missing_components) or len(self.expert_samples) < 8,
            "missing_components": sorted(missing_components),
        }
