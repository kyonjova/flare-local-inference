# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for preserving the ``sidecars`` payload group in rebuild_manifest.declared_views."""

import torch

from ignition.preparation.rebuild_manifest import declare_weights, declared_views


def test_declared_views_preserves_sidecars_payload_group():
    layer_w = torch.zeros((4,), dtype=torch.float32)
    sidecar_w = torch.zeros((4,), dtype=torch.float32)
    misc_w = torch.zeros((4,), dtype=torch.float32)

    declaration = declare_weights(
        {
            "layer0": layer_w,
            "steering": sidecar_w,
            "embed": misc_w,
        },
        components={
            "layer0": "layer-0",
            "steering": "sidecars",
            "embed": "embed",
        },
        layers=(),
    )

    groups = {name: payload_group for name, _owner, _tensor, payload_group, _storage in declared_views(declaration)}
    assert groups["layer0"] == "layer-0"
    assert groups["steering"] == "sidecars"
    assert groups["embed"] == "misc"
