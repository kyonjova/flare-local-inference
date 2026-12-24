# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for CoreParameter.cache_invariant contract declaration and protobuf round-trip."""

import pytest

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p


def test_core_parameter_cache_invariant_contract_and_proto_round_trip():
    isolated = c.core_parameter("steering_scale", 0.0, minimum=0.0, maximum=1.0)
    assert "cache_invariant" not in isolated

    invariant = c.core_parameter(
        "atlas_stir_tool", 0.0, minimum=0.0, maximum=3.0, cache_invariant=True,
    )
    assert invariant["cache_invariant"] is True

    explicit_false = c.core_parameter(
        "steering_scale", 0.0, minimum=0.0, maximum=1.0, cache_invariant=False,
    )
    assert "cache_invariant" not in explicit_false

    with pytest.raises(TypeError, match="cache_invariant must be a bool"):
        c.core_parameter("atlas_stir_tool", 0.0, cache_invariant=1)

    proto_msg = p.CoreParameter(
        name="atlas_stir_tool",
        default_value=0.0,
        range=p.CoreParameterRange(min=0.0, max=3.0),
        cache_invariant=True,
    )
    restored = p.CoreParameter()
    restored.ParseFromString(proto_msg.SerializeToString())
    assert restored.name == "atlas_stir_tool"
    assert restored.cache_invariant is True

    legacy = p.CoreParameter(name="steering_scale", default_value=0.0)
    legacy_restored = p.CoreParameter()
    legacy_restored.ParseFromString(legacy.SerializeToString())
    assert legacy_restored.cache_invariant is False
