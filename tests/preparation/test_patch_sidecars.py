# SPDX-License-Identifier: Apache-2.0
"""Unit tests for fail-closed sidecar hot-patching view extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from ignition.cli.publishing import (
    _extract_guardrail_views,
    _extract_steering_views,
    _infer_sidecar_geometry,
)


@dataclass(frozen=True)
class _FakeView:
    shape: tuple[int, ...]


def _unit_vec(h: int, idx: int = 0) -> torch.Tensor:
    v = torch.zeros(h, dtype=torch.float32)
    v[idx] = 1.0
    return v


def test_infer_sidecar_geometry_handles_high_layer_indices_and_guardrails() -> None:
    cat = {
        "weights.steering.layers[45].basis": _FakeView((2, 64)),
        "weights.steering.layers[45].strength": _FakeView((2,)),
    }
    assert _infer_sidecar_geometry(cat) == (64, 46)

    cat_g = {"weights.guardrails.directions": _FakeView((5, 128))}
    assert _infer_sidecar_geometry(cat_g) == (128, 1)


def test_extract_steering_views_rejects_unpatched_stale_branch_or_layer(tmp_path: Path) -> None:
    pytest.importorskip("hyperflare_recipes.recipes.deepseek41.steering")
    h = 32
    catalog = {
        "weights.steering.layers[10].attention.basis": _FakeView((1, h)),
        "weights.steering.layers[10].attention.strength": _FakeView((1,)),
        "weights.steering.layers[10].shared.basis": _FakeView((1, h)),
        "weights.steering.layers[10].shared.strength": _FakeView((1,)),
    }

    # Matching sidecar (attention + shared via mlp_strength > 0) succeeds.
    good_path = tmp_path / "good.safetensors"
    save_file(
        {
            "layers.10.basis": _unit_vec(h, 0).unsqueeze(0),
            "layers.10.strength": torch.tensor([0.5], dtype=torch.float32),
            "layers.10.mlp_strength": torch.tensor([0.25], dtype=torch.float32),
        },
        str(good_path),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"},
    )
    views = _extract_steering_views(good_path, catalog, hidden_size=h, layer_count=12)
    assert set(views) == set(catalog)

    # Zeroing mlp_strength drops shared.* from SteeringSidecar -> MUST fail closed, never leave stale shared.* active!
    stale_path = tmp_path / "zero_mlp.safetensors"
    save_file(
        {
            "layers.10.basis": _unit_vec(h, 1).unsqueeze(0),
            "layers.10.strength": torch.tensor([0.5], dtype=torch.float32),
            "layers.10.mlp_strength": torch.tensor([0.0], dtype=torch.float32),
        },
        str(stale_path),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"},
    )
    with pytest.raises(ValueError, match="leaves existing compiled core views unpatched"):
        _extract_steering_views(stale_path, catalog, hidden_size=h, layer_count=12)


def test_extract_steering_views_supports_generic_non_ds41_sidecar_v2(tmp_path: Path) -> None:
    pytest.importorskip("hyperflare_recipes.components.steering")
    h = 32
    catalog = {
        "weights.steering.layers[45].basis": _FakeView((1, h)),
        "weights.steering.layers[45].strength": _FakeView((1,)),
    }
    p = tmp_path / "generic_v2.safetensors"
    save_file(
        {
            "layers.45.basis": _unit_vec(h, 2).unsqueeze(0),
            "layers.45.strength": torch.tensor([0.75], dtype=torch.float32),
        },
        str(p),
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"},
    )
    views = _extract_steering_views(p, catalog, hidden_size=h, layer_count=46)
    assert set(views) == set(catalog)


def test_extract_guardrail_views_fails_closed_on_missing_optional_tensors(tmp_path: Path) -> None:
    pytest.importorskip("hyperflare_recipes.components.guardrails")
    h = 32
    catalog = {
        "weights.guardrails.directions": _FakeView((2, h)),
        "weights.guardrails.alphas": _FakeView((2,)),
        "weights.guardrails.gate_dirs": _FakeView((2, h)),
        "weights.guardrails.gate_taus": _FakeView((2,)),
    }
    p = tmp_path / "no_gate.safetensors"
    save_file(
        {
            "tools.direction": torch.stack([_unit_vec(h, 0), _unit_vec(h, 1)]),
            "tools.alpha": torch.tensor([0.5, 0.5], dtype=torch.float32),
        },
        str(p),
        metadata={"format": "flare-runtime-guardrails-v1", "schema_version": "1"},
    )
    with pytest.raises(ValueError, match="leaves existing compiled core views unpatched"):
        _extract_guardrail_views(p, catalog, hidden_size=h)
