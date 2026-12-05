# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Restored static reduction winners retain their compiled candidate set."""

import threading
import pickle
import copy
from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import triton

from torch._inductor.codecache import StaticAutotunerFuture

from ignition.preparation.device_binding import _freeze_tuning_winners, bind_device, relocate_inductor
from torch._inductor.runtime.hints import HeuristicType
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    StaticTritonCompileResult,
)


def restored_reduction(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU restore regression initialized CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    tuner = CachingAutotuner.__new__(CachingAutotuner)
    tuner.lock = threading.Lock()
    tuner._plugins = []
    tuner.inductor_meta = {"kernel_name": "restored_reduction"}
    tuner.filename = "/nonexistent/restored_reduction.py"
    tuner.triton_meta = {"device": 0}
    tuner.autotune_cache_info = {"autotune_cache_state": "hit"}
    tuner.device_props = SimpleNamespace(type="cuda", major=10,
        regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048,
        multi_processor_count=152, warp_size=32, warp_size_or_default=32)
    tuner.size_hints = {"x": 16384, "r0_": 4096}
    tuner.heuristic_type = HeuristicType.REDUCTION
    tuner.deterministic_mode = False
    tuner.launchers = []
    tuner.configs = None
    tuner.fn = SimpleNamespace(fn=object())
    tuner._cached_launcher = None

    def compile_config(config):
        return StaticTritonCompileResult(
            SimpleNamespace(n_regs=64), config, {}, tuner.inductor_meta)

    selected = triton.Config({"XBLOCK": 8, "R0_BLOCK": 256}, num_warps=4,
                             num_stages=1)
    tuner.compile_results = [compile_config(selected)]
    # Driver-bound compilation/loading is replaced at its boundary. Cache
    # recheck, precompile ordering and occupancy candidate generation are real.
    tuner._precompile_worker = lambda: None
    tuner._ensure_kernel_loaded = lambda: None
    tuner._precompile_config = compile_config
    tuner._make_launchers = lambda: setattr(tuner, "launchers", [
        SimpleNamespace(config=result.config) for result in tuner.compile_results])
    return tuner, selected


def test_static_restore_reintroduces_candidates_without_preserved_winner(monkeypatch):
    tuner, selected = restored_reduction(monkeypatch)
    future = StaticAutotunerFuture(tuner)
    future.reload_kernel_from_src = lambda: tuner
    assert future.result() is tuner
    assert tuner.autotune_cache_info["autotune_cache_state"] == "miss"
    assert [result.config.kwargs["R0_BLOCK"] for result in tuner.compile_results] == [256, 128, 64]
    assert tuner.compile_results[0].config is selected
    assert len(tuner.launchers) == 3


def test_prepared_winner_does_not_reopen_occupancy_search(monkeypatch):
    tuner, selected = restored_reduction(monkeypatch)
    # Cached eligibility can already exist when the artifact is copied.
    assert tuner._could_rblock_scale
    metadata = tuner.inductor_meta
    _freeze_tuning_winners(SimpleNamespace(static_autotuners=[
        SimpleNamespace(cache_key="reduction-key", kernel=tuner, kernel_name="restored_reduction")]))
    assert metadata.get("dynamic_scale_rblock") is None
    future = StaticAutotunerFuture(tuner)
    future.reload_kernel_from_src = lambda: tuner
    assert future.result() is tuner
    assert len(tuner.launchers) == len(tuner.compile_results) == 1
    assert tuner.compile_results[0].config is selected
    assert tuner.launchers[0].config.kwargs == {"XBLOCK": 8, "R0_BLOCK": 256}


def test_frozen_config_restores_exact_state_after_torch_cache_recheck(monkeypatch):
    tuner, selected = restored_reduction(monkeypatch)
    state = copy.deepcopy(vars(selected))
    tuner.compile_results[0]._flare_config_state = state
    bundle = SimpleNamespace(static_autotuners=[
        SimpleNamespace(cache_key='reduction-key', kernel=tuner, kernel_name='restored_reduction')])
    _freeze_tuning_winners(bundle)
    future = StaticAutotunerFuture(tuner)
    future.reload_kernel_from_src = lambda: tuner
    assert future.result() is tuner
    assert 'found_by_coordesc' not in state
    assert vars(selected)['found_by_coordesc'] is False
    _freeze_tuning_winners(bundle)
    assert vars(selected) == state


@pytest.mark.parametrize("pending", ["multiple", "empty", "coordesc", "combo"])
def test_prepared_winner_rejects_unresolved_selection(monkeypatch, pending):
    tuner, _ = restored_reduction(monkeypatch)
    if pending == "multiple":
        tuner.compile_results *= 2
    elif pending == "empty":
        tuner.compile_results.clear()
    elif pending == "coordesc":
        tuner.inductor_meta["coordinate_descent_tuning"] = True
    else:
        tuner.inductor_meta["combo_tuning_groups"] = [1]
    with pytest.raises(ValueError, match="unresolved|pending"):
        _freeze_tuning_winners(SimpleNamespace(static_autotuners=[
            SimpleNamespace(cache_key="reduction-key", kernel=tuner, kernel_name="restored_reduction")]))


@pytest.mark.parametrize("selection,marker", [
    ("coordinate_descent_tuning", "found_by_coordesc"),
    ("combo_tuning_groups", "found_by_combo_autotune"),
])
def test_prepared_winner_accepts_completed_refinement(monkeypatch, selection, marker):
    tuner, selected = restored_reduction(monkeypatch)
    tuner.inductor_meta[selection] = True
    setattr(selected, marker, True)
    _freeze_tuning_winners(SimpleNamespace(static_autotuners=[
        SimpleNamespace(cache_key="reduction-key", kernel=tuner, kernel_name="restored_reduction")]))
    assert tuner.compile_results[0].config is selected
    assert getattr(selected, marker)


@pytest.mark.parametrize("kind,deterministic", [
    (HeuristicType.TEMPLATE, False), (HeuristicType.USER_AUTOTUNE, False),
    (HeuristicType.FIXED, False), (HeuristicType.REDUCTION, True),
])
def test_ineligible_coordinate_descent_needs_no_completion_marker(monkeypatch, kind, deterministic):
    tuner, selected = restored_reduction(monkeypatch)
    tuner.heuristic_type = kind
    tuner.deterministic_mode = deterministic
    tuner.inductor_meta["coordinate_descent_tuning"] = True
    _freeze_tuning_winners(SimpleNamespace(static_autotuners=[
        SimpleNamespace(cache_key="reduction-key", kernel=tuner, kernel_name="restored_reduction")]))
    assert tuner.compile_results[0].config is selected


def test_frozen_tuning_contract_is_scoped_and_default_binding_is_unchanged():
    from ignition.preparation.device_binding import _FREEZE_TUNING

    entry = object()
    assert relocate_inductor(entry, torch.device("cuda", 0)) is None
    with bind_device("cuda:0"):
        assert relocate_inductor(entry, torch.device("cuda", 0)) is None
        with pytest.raises(RuntimeError, match="binding failed"):
            with bind_device("cuda:0", freeze_tuning=True):
                assert _FREEZE_TUNING.get()
                raise RuntimeError("binding failed")
        assert not _FREEZE_TUNING.get()
    assert not _FREEZE_TUNING.get()
    with pytest.raises(TypeError, match="boolean"):
        with bind_device("cuda:0", freeze_tuning=1):
            pass


def test_forward_cache_load_requests_its_compile_time_contract(tmp_path, monkeypatch):
    from ignition.preparation.aot import ForwardCache, _BindingsChecked, _CHECK_BINDINGS
    from ignition.preparation.device_binding import _FREEZE_TUNING

    path = tmp_path / "artifact.bin"
    path.write_bytes(b"compiled-forward")
    owner = object()
    observed = []
    class Artifact:
        def guard_check(self, bound):
            return bound is owner
        def __call__(self, bound):
            assert _CHECK_BINDINGS.get()
            raise _BindingsChecked
    def load(file):
        observed.append(_FREEZE_TUNING.get())
        return Artifact()
    monkeypatch.setattr(torch.compiler, "load_compiled_function", load)
    monkeypatch.setattr("ignition.preparation.aot.release_unused", lambda **_: None)
    cache = ForwardCache.__new__(ForwardCache)
    cache.device = torch.device("cuda", 0)
    for frozen in (False, True):
        cache.options = {"triton.autotune_at_compile_time": frozen}
        assert cache._load(owner, path).cache_hit
    assert observed == [False, True]
    assert not _FREEZE_TUNING.get()


DeviceProperties = namedtuple("DeviceProperties", "index")


@dataclass
class StoredEntry:
    cache_key: str
    kernel: object
    kernel_name: str


@dataclass
class StoredArtifact:
    device: int


@dataclass
class StoredBundle:
    static_autotuners: list
    kernel_artifacts: list


class StoredTuner:
    is_statically_launchable = CachingAutotuner.is_statically_launchable


@pytest.mark.parametrize("target", [0, 1])
def test_artifact_binding_freezes_an_unpickled_entry_before_deserialization(monkeypatch, target):
    import importlib
    import zlib
    from torch._inductor.output_code import CompiledFxGraph
    from torch.utils._ordered_set import OrderedSet
    from torch._inductor.async_compile import CompiledTritonKernels
    from torch._inductor.codecache import code_hash
    from torch._functorch._aot_autograd import aot_autograd_result
    from torch._functorch._aot_autograd.runtime_wrappers import SerializableCompiledFunction
    from torch._functorch._aot_autograd.utils import simple_wraps
    from ignition.preparation import aot
    standalone_compile = importlib.import_module('torch._inductor.standalone_compile')

    tuner, selected = restored_reduction(monkeypatch)
    stored = StoredTuner()
    stored.compile_results = tuner.compile_results
    stored.compile_results[0].compile_meta["device"] = 0
    stored.inductor_meta = tuner.inductor_meta
    stored.triton_meta = {"device": 0}
    stored.device_props = DeviceProperties(0)
    stored._could_rblock_scale = True
    kernel_source = "device = DeviceProperties(index=0)\n"
    graph = CompiledFxGraph.__new__(CompiledFxGraph)
    graph.compiled_fn_runner = None
    graph.device_idxs = OrderedSet((0,))
    graph.source_code = ("torch.cuda.set_device(0)\n"
                         "stream = get_raw_stream(0)\n"
                         "kernel = async_compile.triton('reduction', " + repr(kernel_source) + ")\n")
    graph.cache_key = code_hash(graph.source_code)
    graph._triton_bundle = StoredBundle(static_autotuners=[
        StoredEntry(CompiledTritonKernels.key(kernel_source), stored, "restored_reduction")],
        kernel_artifacts=[StoredArtifact(0)])
    entry = SimpleNamespace(compiled_fw=SimpleNamespace(result=graph), compiled_bw=None)
    data = pickle.dumps((entry, {}, {}))
    observed = []
    def deserialize(copied):
        observed.append(copied)
        frozen = copied.compiled_fw.result._triton_bundle.static_autotuners[0].kernel
        assert frozen.inductor_meta["dynamic_scale_rblock"] is False
        assert "_could_rblock_scale" not in vars(frozen)
        owner = SerializableCompiledFunction(lambda args: None, lambda: copied)
        @simple_wraps(owner)
        def compiled(*args):
            return owner(list(args))
        compiled.serialize = owner.serialize
        return compiled
    monkeypatch.setattr(aot_autograd_result, "deserialize_bundled_cache_entry", deserialize)
    monkeypatch.setattr(standalone_compile, "AOTCompiledArtifact", lambda compiled: compiled)
    with bind_device(f"cuda:{target}", freeze_tuning=True):
        compiled, compressed = aot._load_inductor(data, torch.device("cuda", 0))
    copied = observed[0]
    copied_graph = copied.compiled_fw.result
    portable = pickle.loads(zlib.decompress(compressed))[0].compiled_fw.result
    restored = portable._triton_bundle.static_autotuners[0].kernel
    assert copied is not entry
    assert restored.compile_results[0].config.kwargs == selected.kwargs
    assert restored.device_props.index == target
    assert restored.triton_meta["device"] == target
    assert restored.compile_results[0].compile_meta["device"] == target
    assert portable.device_idxs == OrderedSet((target,))
    assert portable._triton_bundle.kernel_artifacts[0].device == target
    assert portable.cache_key == code_hash(portable.source_code)
    if target:
        assert f"torch.cuda.set_device({target})" in portable.source_code
        assert portable._triton_bundle.static_autotuners[0].cache_key != graph._triton_bundle.static_autotuners[0].cache_key
    else:
        assert portable.source_code == graph.source_code
    assert copied_graph._triton_bundle.kernel_artifacts == []
    assert compiled.serialize() is copied
    assert stored._could_rblock_scale is True
    assert "dynamic_scale_rblock" not in stored.inductor_meta
    assert graph._triton_bundle.kernel_artifacts == [StoredArtifact(0)]


def test_effective_last_snapshot_preserves_the_tuned_winner(monkeypatch):
    initial, _ = restored_reduction(monkeypatch)
    initial.compile_results *= 2
    winner, selected = restored_reduction(monkeypatch)
    snapshots = [SimpleNamespace(cache_key="same-key", kernel_name="reduction", kernel=kernel)
                 for kernel in (initial, winner)]
    bundle = SimpleNamespace(static_autotuners=snapshots.copy())
    _freeze_tuning_winners(bundle)
    assert bundle.static_autotuners == snapshots[1:]
    assert bundle.static_autotuners[0].kernel.compile_results[0].config is selected
    assert len(initial.compile_results) == 2
    with pytest.raises(ValueError, match="unresolved"):
        _freeze_tuning_winners(SimpleNamespace(static_autotuners=snapshots[::-1]))


def test_snapshot_and_freeze_prune_or_reject_non_static_triton_compile_results(monkeypatch):
    import zlib
    from torch._inductor.runtime.triton_heuristics import TritonCompileResult
    from triton.compiler import CompiledKernel
    from ignition.preparation.inductor_tuning import (
        InductorSelections,
        _sanitize_static_bundle,
        _snapshot,
    )

    # Simulate a Triton 3.8 CompiledKernel whose local KernelMetadata namedtuple cannot be pickled.
    def _make_non_static(config):
        kernel = CompiledKernel.__new__(CompiledKernel)
        LocalKernelMetadata = namedtuple("KernelMetadata", ["name"])
        kernel.metadata = LocalKernelMetadata("triton_unpicklable")
        kernel.packed_metadata = None
        kernel.module = None
        kernel.function = None
        return TritonCompileResult(kernel, config, {}, {"kernel_name": "restored_reduction"})

    tuner, selected = restored_reduction(monkeypatch)
    tuner.compile_results[0].kernel.cubin_raw = b"cubin-bytes"
    for attr in ("_precompile_worker", "_ensure_kernel_loaded", "_precompile_config", "_make_launchers"):
        tuner.__dict__.pop(attr, None)
    tuner.fn = SimpleNamespace(fn=None, __globals__={}, used_global_vals=None, repr=str)
    tuner.benchmark_failure_reasons = {}
    stored = StoredTuner()
    stored.compile_results = list(tuner.compile_results)
    stored.inductor_meta = dict(tuner.inductor_meta)
    stored.triton_meta = {"device": 0}
    stored.device_props = DeviceProperties(0)
    losing_cfg = triton.Config({"XBLOCK": 16, "R0_BLOCK": 128}, num_warps=4, num_stages=1)
    non_static = _make_non_static(losing_cfg)
    tuner.compile_results.append(non_static)
    tuner.launchers = [SimpleNamespace(config=selected)]

    # When the winning launcher is static, _snapshot prunes away the non-static candidate before deepcopy/pickle.
    entry = StoredEntry("reduction-key", stored, "restored_reduction")
    snapped = _snapshot(entry, tuner)
    assert len(snapped.kernel.compile_results) == 1
    assert isinstance(snapped.kernel.compile_results[0], StaticTritonCompileResult)
    # Pickling the snapped bundle succeeds without hitting KernelMetadata PicklingError.
    bundle = StoredBundle(static_autotuners=[snapped], kernel_artifacts=[])
    _sanitize_static_bundle(bundle, frozen=True)
    _freeze_tuning_winners(bundle)
    assert pickle.dumps(bundle)

    # When the winning launcher itself is non-static, _snapshot and freeze reject it with TypeError.
    bad_tuner, _ = restored_reduction(monkeypatch)
    bad_tuner.compile_results = [_make_non_static(losing_cfg)]
    bad_tuner.launchers = [SimpleNamespace(config=losing_cfg)]
    with pytest.raises(TypeError, match="non-static compile result.*StaticTritonCompileResult"):
        _snapshot(StoredEntry("bad-key", stored, "restored_reduction"), bad_tuner)

    # Unfrozen bundle sanitization drops stray non-static entries when static entries remain,
    # and rejects bundles whose only entry is non-static.
    mixed_stored = StoredTuner()
    mixed_stored.compile_results = [tuner.compile_results[0], _make_non_static(losing_cfg)]
    mixed_stored.inductor_meta = dict(tuner.inductor_meta)
    mixed_bundle = StoredBundle(
        static_autotuners=[StoredEntry("mixed", mixed_stored, "restored_reduction")],
        kernel_artifacts=[],
    )
    _sanitize_static_bundle(mixed_bundle, frozen=False)
    assert len(mixed_stored.compile_results) == 1
    assert isinstance(mixed_stored.compile_results[0], StaticTritonCompileResult)

    only_bad_stored = StoredTuner()
    only_bad_stored.compile_results = [_make_non_static(losing_cfg)]
    only_bad_stored.inductor_meta = dict(tuner.inductor_meta)
    only_bad_bundle = StoredBundle(
        static_autotuners=[StoredEntry("bad", only_bad_stored, "restored_reduction")],
        kernel_artifacts=[],
    )
    with pytest.raises(TypeError, match="non-static compile result"):
        _sanitize_static_bundle(only_bad_bundle, frozen=False)

    # End-to-end InductorSelections.freeze rejects a tuner retaining a non-static winner before pickle.dumps.
    sel = InductorSelections(torch.device("cpu"))
    fake_graph = SimpleNamespace(_triton_bundle=bundle)
    fake_backend = SimpleNamespace(
        _serialized_artifact=zlib.compress(pickle.dumps((SimpleNamespace(compiled_fw=SimpleNamespace(result=fake_graph)), {}, {}))),
        _tuning_frozen=False,
    )
    bound = SimpleNamespace()
    sel.forwards[id(bound)] = (fake_backend, fake_graph, {"bad-key": ("id", entry, bad_tuner)})
    with pytest.raises(TypeError, match="non-static compile result"):
        sel.freeze(bound)
