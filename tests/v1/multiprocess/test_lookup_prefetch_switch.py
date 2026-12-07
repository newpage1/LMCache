# SPDX-License-Identifier: Apache-2.0
"""Tests for the ``lookup_prefetch`` switch and its query-only mode.

These tests pin three contracts:

1. Configuration semantics: ``lookup_prefetch`` defaults to ``True``
   (the prefetching behavior), is strictly bool-typed, and rejects
   non-positive / non-finite ``retrieve_load_timeout_seconds`` values
   with readable ``ValueError`` messages at construction time.
2. Query-only lookups (``lookup_prefetch=False``): ``LOOKUP`` answers
   the hit set from a transient L1 probe plus L2 lookup queries without
   submitting any prefetch task, holds no L1 read locks after it
   returns, and reports the full hit count.
3. Deferred RETRIEVE loading and lock bookkeeping: ``RETRIEVE`` loads
   L2 hits into L1 in query-only mode, adopts the load's read-lock
   owners into the session, releases them on completion, and skips the
   lookup-era release paths that query-only lookups never locked.
"""

# Standard
import argparse
import math
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import PrefetchTaskSpec
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.multiprocess.config import (
    MPServerConfig,
    add_mp_server_args,
    parse_args_to_mp_server_config,
)
from lmcache.v1.multiprocess.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.engine_module import ModuleBuildContext
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as driven_mod
from lmcache.v1.multiprocess.modules.deferred_retrieve import (
    DeferredRetrieveLoader,
)
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import Session
from lmcache.v1.multiprocess.token_hasher import TokenHasher

CHUNK_SIZE = 16
L1_HIT_CHUNKS = 2


def _make_key(n_chunks: int) -> IPCCacheServerKey:
    """Build a full-range lookup key (one kv rank, full attention)."""
    n_tokens = n_chunks * CHUNK_SIZE
    return IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=range(n_tokens),
        start=0,
        end=n_tokens,
        request_id="r",
        num_kv_readers=1,
    )


def _lookup_ctx(n_chunks: int) -> MagicMock:
    """Build a MagicMock lookup context with one full-attention group."""
    ctx = MagicMock()
    ctx.chunk_size = CHUNK_SIZE
    ctx.token_hasher.compute_packed_chunk_hashes.return_value = [
        bytes([i]) * 4 for i in range(n_chunks)
    ]
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry.find.return_value = MagicMock()
    ctx.layout_desc_registry.find_group_layout_descs.return_value = {0: MagicMock()}
    ctx.layout_desc_registry.find_attn_desc.return_value = SimpleNamespace(
        num_chunks_in_sw=[-1], num_object_groups=1
    )
    return ctx


def _bitmap(n_chunks: int, *hits: int) -> Bitmap:
    bitmap = Bitmap(n_chunks)
    for i in hits:
        bitmap.set(i)
    return bitmap


# ---------------------------------------------------------------------------
# 1. Configuration semantics
# ---------------------------------------------------------------------------


def test_lookup_prefetch_defaults_to_on() -> None:
    config = MPServerConfig()
    assert config.lookup_prefetch is True
    assert config.retrieve_load_timeout_seconds == 30.0


def test_lookup_prefetch_accepts_bool_false() -> None:
    assert MPServerConfig(lookup_prefetch=False).lookup_prefetch is False


@pytest.mark.parametrize("value", [1, 0, "true", "false", None, [True], 1.0])
def test_lookup_prefetch_rejects_non_bool(value: object) -> None:
    with pytest.raises(ValueError, match="lookup_prefetch must be a bool"):
        MPServerConfig(lookup_prefetch=value)


def test_retrieve_load_timeout_accepts_positive_float() -> None:
    config = MPServerConfig(retrieve_load_timeout_seconds=1.5)
    assert config.retrieve_load_timeout_seconds == 1.5


@pytest.mark.parametrize(
    "value",
    [0, -1.5, float("inf"), -math.inf, float("nan"), "30", True],
)
def test_retrieve_load_timeout_rejects_invalid(value: object) -> None:
    with pytest.raises(ValueError, match="retrieve_load_timeout_seconds"):
        MPServerConfig(retrieve_load_timeout_seconds=value)


def _parse_mp(argv: list[str]) -> MPServerConfig:
    parser = argparse.ArgumentParser()
    add_mp_server_args(parser)
    return parse_args_to_mp_server_config(parser.parse_args(argv))


def test_cli_lookup_prefetch_flags() -> None:
    assert _parse_mp([]).lookup_prefetch is True
    assert _parse_mp(["--lookup-prefetch"]).lookup_prefetch is True
    assert _parse_mp(["--no-lookup-prefetch"]).lookup_prefetch is False


def test_cli_retrieve_load_timeout_parsed() -> None:
    config = _parse_mp(
        ["--no-lookup-prefetch", "--retrieve-load-timeout-seconds", "12.5"]
    )
    assert config.lookup_prefetch is False
    assert config.retrieve_load_timeout_seconds == 12.5


def test_cli_retrieve_load_timeout_rejects_garbage() -> None:
    parser = argparse.ArgumentParser()
    add_mp_server_args(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--retrieve-load-timeout-seconds", "abc"])


# ---------------------------------------------------------------------------
# 2. Query-only lookup behavior
# ---------------------------------------------------------------------------


def test_off_mode_lookup_submits_no_prefetch_task() -> None:
    ctx = _lookup_ctx(4)
    module = LookupModule(ctx, lookup_prefetch=False)
    module.lookup(_make_key(4), 1)
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    with module._prefetch_job_lock:
        job = module._prefetch_jobs["r"]
    assert job.query_state is not None
    assert job.handle.prefetch_request_id == -1
    module.close()


def test_on_mode_lookup_still_submits_prefetch_task() -> None:
    ctx = _lookup_ctx(4)
    module = LookupModule(ctx)
    module.lookup(_make_key(4), 1)
    ctx.storage_manager.submit_prefetch_task.assert_called_once()
    (spec,) = ctx.storage_manager.submit_prefetch_task.call_args.args
    assert isinstance(spec, PrefetchTaskSpec)
    assert spec.num_kv_readers == 1
    with module._prefetch_job_lock:
        job = module._prefetch_jobs["r"]
    assert job.query_state is None
    module.close()


def test_off_mode_lookup_resolves_hit_set_from_probe() -> None:
    """The query-only probe reports the L1+L2 hit set without prefetching."""
    n_chunks = 4
    ctx = _lookup_ctx(n_chunks)

    manager = MagicMock()
    probe_calls: list[list[object]] = []
    finished: list[list[object]] = []

    def _reserve_read(keys: list[object], num_readers: int) -> dict:
        probe_calls.append(list(keys))
        return {
            key: (
                (L1Error.SUCCESS, MagicMock())
                if i < L1_HIT_CHUNKS
                else (L1Error.KEY_NOT_EXIST, MagicMock())
            )
            for i, key in enumerate(keys)
        }

    def _finish_read(keys: list[object], num_readers: int) -> None:
        finished.append(list(keys))

    manager.reserve_read.side_effect = _reserve_read
    manager.finish_read.side_effect = _finish_read
    ctx.storage_manager.l1_managers = [manager]

    adapter = MagicMock()
    unlocked: list[list[object]] = []

    def _submit_unlock(keys: list[object]) -> None:
        unlocked.append(list(keys))

    adapter.submit_lookup_and_lock_task.return_value = 123
    # L2 holds every chunk the L1 probe missed.
    adapter.query_lookup_and_lock_result.return_value = _bitmap(
        n_chunks, *range(L1_HIT_CHUNKS, n_chunks)
    )
    adapter.submit_unlock.side_effect = _submit_unlock
    ctx.storage_manager.l2_adapters = [(MagicMock(), adapter)]

    module = LookupModule(ctx, lookup_prefetch=False)
    module.lookup(_make_key(n_chunks), 1)
    assert module.wait_prefetch_status("r", 5) == n_chunks
    module.close()

    probe_keys = probe_calls[0]
    # The transient L1 probe lock is released on exactly the hit keys.
    assert finished == [probe_keys[:L1_HIT_CHUNKS]]
    # The L2 lookup lock is released on exactly the L2-only keys.
    assert unlocked == [probe_keys[L1_HIT_CHUNKS:]]
    # No prefetch task ever moved data.
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    session = ctx.session_manager.get_or_create.return_value
    session.record_prefetch_result.assert_called_once()
    hit_chunks = session.record_prefetch_result.call_args.args[0]
    assert hit_chunks == n_chunks


def test_off_mode_lookup_all_miss_reports_zero() -> None:
    ctx = _lookup_ctx(4)
    module = LookupModule(ctx, lookup_prefetch=False)
    module.lookup(_make_key(4), 1)
    assert module.wait_prefetch_status("r", 5) == 0
    module.close()


def test_off_mode_query_failure_degrades_to_all_miss() -> None:
    ctx = _lookup_ctx(4)
    adapter = MagicMock()
    adapter.submit_lookup_and_lock_task.side_effect = RuntimeError("l2 down")
    ctx.storage_manager.l2_adapters = [(MagicMock(), adapter)]
    module = LookupModule(ctx, lookup_prefetch=False)
    module.lookup(_make_key(4), 1)
    assert module.wait_prefetch_status("r", 5) == 0
    module.close()


# ---------------------------------------------------------------------------
# 3. Lookup lock release in query-only mode
# ---------------------------------------------------------------------------


def test_free_lookup_locks_skipped_when_lookup_prefetch_disabled() -> None:
    ctx = _lookup_ctx(4)
    session = ctx.session_manager.get_or_create.return_value
    session.lookup_prefetch_enabled = False
    module = LookupModule(ctx, lookup_prefetch=False)
    module.free_lookup_locks(_make_key(4), 1)
    ctx.storage_manager.finish_read_prefetched.assert_not_called()
    module.close()


# ---------------------------------------------------------------------------
# 4. Session deferred-load bookkeeping
# ---------------------------------------------------------------------------


def _session_with_off_lookup() -> Session:
    session = Session(request_id="r", hasher=TokenHasher())
    session.begin_lookup(_make_key(4), (-1,), lookup_prefetch_enabled=False)
    return session


def test_session_adopt_and_claim_deferred_owners() -> None:
    session = _session_with_off_lookup()
    key = _worker_key()
    owners = {"g0c0": 3, "g0c1": 3}
    session.adopt_deferred_load_owners(7, key, owners)
    assert session.claim_deferred_load_owners(7, key) == owners
    # Exactly-once: a second claim (duplicate RETRIEVE) gets nothing.
    assert session.claim_deferred_load_owners(7, key) is None
    # The ownership map is lookup-scoped like the on-mode record: it persists
    # until the next begin_lookup (record_fetch_owners semantics), while the
    # claim record -- the release accounting -- is exhausted.
    assert session.get_prefetch_owners() == owners


def test_session_claim_range_mismatch_preserves_entry() -> None:
    session = _session_with_off_lookup()
    key = _worker_key()
    session.adopt_deferred_load_owners(7, key, {"g0c0": 3})
    other = _worker_key(2)
    assert session.claim_deferred_load_owners(7, other) is None
    assert session.claim_deferred_load_owners(7, key) == {"g0c0": 3}


def test_session_discard_deferred_owners() -> None:
    session = _session_with_off_lookup()
    key = _worker_key()
    session.adopt_deferred_load_owners(7, key, {"g0c0": 3})
    session.discard_deferred_load_owners(7, key)
    assert session.claim_deferred_load_owners(7, key) is None


def test_session_failed_retrieve_release_skipped_when_off() -> None:
    session = _session_with_off_lookup()
    session.record_prefetch_result(4, (0,), l1_owners=None)
    key = _worker_key(2)
    assert session.prepare_failed_retrieve_release(key) is None


# ---------------------------------------------------------------------------
# 5. DeferredRetrieveLoader
# ---------------------------------------------------------------------------


def _loader_ctx(session: Session | None) -> MagicMock:
    ctx = MagicMock()
    ctx.session_manager.get.return_value = session
    return ctx


def _worker_key(n_chunks: int = 4) -> IPCCacheServerKey:
    """Build a worker-scoped RETRIEVE key (worker_id set)."""
    n_tokens = n_chunks * CHUNK_SIZE
    return IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=0,
        token_ids=range(n_tokens),
        start=0,
        end=n_tokens,
        request_id="r",
        num_kv_readers=1,
    )


def test_loader_load_success_adopts_owners() -> None:
    session = _session_with_off_lookup()
    ctx = _loader_ctx(session)
    ctx.storage_manager.wait_prefetch_status.return_value = True
    owners = {"g0c0": 0, "g0c1": 0}
    ctx.storage_manager.query_prefetch_status.return_value = MagicMock(l1_owners=owners)
    loader = DeferredRetrieveLoader(ctx, 0.2)
    key = _worker_key()
    keys = ["g0c0", "g0c1"]

    result = loader.load(7, key, [0], [keys], [-1], {0: MagicMock()})

    assert result == owners
    assert session.claim_deferred_load_owners(7, key) == owners
    spec = ctx.storage_manager.submit_prefetch_task.call_args.args[0]
    assert spec.num_kv_readers == 1
    assert spec.fetching_policy == "prefix"
    assert spec.key_groups[0].keys == keys
    assert spec.key_groups[0].sliding_window_size == -1


def test_loader_partial_coverage_releases_and_fails() -> None:
    session = _session_with_off_lookup()
    ctx = _loader_ctx(session)
    ctx.storage_manager.wait_prefetch_status.return_value = True
    ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
        l1_owners={"g0c1": 0}
    )
    loader = DeferredRetrieveLoader(ctx, 0.2)
    key = _worker_key()

    result = loader.load(7, key, [0], [["g0c0", "g0c1"]], [-1], {0: MagicMock()})

    assert result is None
    finish_args = ctx.storage_manager.finish_read_prefetched.call_args
    assert finish_args.args[0] == ["g0c1"]
    assert finish_args.kwargs["read_locks"] == 1
    assert session.claim_deferred_load_owners(7, key) is None


def test_loader_timeout_abandons_to_drain_thread() -> None:
    session = _session_with_off_lookup()
    ctx = _loader_ctx(session)
    released = threading.Event()

    def _finish(*args: object, **kwargs: object) -> None:
        released.set()

    ctx.storage_manager.finish_read_prefetched.side_effect = _finish
    # First wait (the load) times out; the drain thread's wait completes.
    ctx.storage_manager.wait_prefetch_status.side_effect = [False, True]
    ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
        l1_owners={"g0c0": 0}
    )
    loader = DeferredRetrieveLoader(ctx, 0.05)
    key = _worker_key()

    assert loader.load(7, key, [0], [["g0c0"]], [-1], {0: MagicMock()}) is None
    # The drain thread releases the abandoned load's owners once the
    # transfer completes.
    assert released.wait(timeout=5)
    finish_args = ctx.storage_manager.finish_read_prefetched.call_args
    assert finish_args.args[0] == ["g0c0"]
    assert finish_args.kwargs["l1_owners"] == {"g0c0": 0}


def test_loader_session_missing_releases_owners() -> None:
    ctx = _loader_ctx(_session_with_off_lookup())
    ctx.storage_manager.wait_prefetch_status.return_value = True
    ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
        l1_owners={"g0c0": 0}
    )
    # The session ends between submit and completion.
    ctx.session_manager.get.return_value = None
    loader = DeferredRetrieveLoader(ctx, 0.2)
    key = _worker_key()

    assert loader.load(7, key, [0], [["g0c0"]], [-1], {0: MagicMock()}) is None
    ctx.storage_manager.finish_read_prefetched.assert_called_once()


def test_loader_submit_failure_returns_none() -> None:
    ctx = _loader_ctx(_session_with_off_lookup())
    ctx.storage_manager.submit_prefetch_task.side_effect = RuntimeError("down")
    loader = DeferredRetrieveLoader(ctx, 0.2)
    key = _worker_key()

    assert loader.load(7, key, [0], [["g0c0"]], [-1], {0: MagicMock()}) is None


# ---------------------------------------------------------------------------
# 6. Transfer-module wiring
# ---------------------------------------------------------------------------


def _build_ctx(lookup_prefetch: bool, timeout: float = 5.0) -> ModuleBuildContext:
    return ModuleBuildContext(
        MagicMock(),
        MPServerConfig(
            lookup_prefetch=lookup_prefetch, retrieve_load_timeout_seconds=timeout
        ),
        MagicMock(),
    )


def test_lookup_module_create_reads_switch_from_config() -> None:
    build_ctx = _build_ctx(lookup_prefetch=False)
    module = LookupModule.create(build_ctx)
    assert module is not None
    assert module._lookup_prefetch is False
    assert module._query_executor is not None


def test_lmcache_driven_create_reads_switch_from_config() -> None:
    build_ctx = _build_ctx(lookup_prefetch=False, timeout=12.5)
    module = LMCacheDrivenTransferModule.create(build_ctx)
    assert module is not None
    assert module._lookup_prefetch is False
    assert module._deferred_loader._timeout_seconds == 12.5


def test_engine_driven_create_reads_switch_from_config() -> None:
    build_ctx = _build_ctx(lookup_prefetch=False, timeout=12.5)
    build_ctx.mp_config.supported_transfer_mode = "engine_driven"
    module = EngineDrivenTransferModule.create(build_ctx)
    assert module is not None
    assert module._lookup_prefetch is False
    assert module._deferred_loader._timeout_seconds == 12.5


def test_transfer_mode_exclusions_still_apply() -> None:
    build_ctx = _build_ctx(lookup_prefetch=False)
    build_ctx.mp_config.supported_transfer_mode = "engine_driven"
    assert LMCacheDrivenTransferModule.create(build_ctx) is None
    build_ctx = _build_ctx(lookup_prefetch=False)
    build_ctx.mp_config.supported_transfer_mode = "lmcache_driven"
    assert EngineDrivenTransferModule.create(build_ctx) is None


# ---------------------------------------------------------------------------
# 7. Query-only RETRIEVE defers the L2 load
# ---------------------------------------------------------------------------


def _off_retrieve_module(
    monkeypatch: pytest.MonkeyPatch,
    load_result: object,
) -> tuple[LMCacheDrivenTransferModule, MagicMock, list[list[str]]]:
    """Build a retrieve-ready module in query-only mode via ``__new__``.

    ``__new__`` bypasses ``__init__``, so the attributes ``retrieve``
    consults are set by hand, mirroring ``test_lmcache_driven_transfer_skip``.
    """
    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)
    module._lookup_prefetch = False
    module._deferred_loader = MagicMock()
    module._deferred_loader.load.return_value = load_result

    num_chunks = 2
    kvlgm = SimpleNamespace(
        num_object_groups=1,
        num_kernel_groups=1,
        get_attn_desc=lambda: SimpleNamespace(num_chunks_in_sw=[-1], group_kinds=()),
    )
    cache_context = MagicMock()
    cache_context.kv_layer_groups_manager = kvlgm
    cache_context.calculate_num_blocks.return_value = 1
    cache_context.max_batch_size = 8
    entry = SimpleNamespace(
        cache_context=cache_context, model_name="m", event_backend=MagicMock()
    )
    module.get_and_touch_context_entry = MagicMock(return_value=entry)

    ctx = MagicMock()
    ctx.get_read_owners.return_value = None
    ctx.chunk_size = 256
    ctx.null_block_id = 0
    ctx.resolve_obj_keys.return_value = [[f"g0c{c}" for c in range(num_chunks)]]
    module._ctx = ctx

    read_calls: list[list[str]] = []

    def fake_read(keys: list[str], l1_owners: object = None) -> tuple:
        read_calls.append(list(keys))
        return list(keys), [
            MagicMock(get_size=MagicMock(return_value=10)) for _ in keys
        ]

    ctx.storage_manager.unsafe_read = MagicMock(side_effect=fake_read)

    transfer_calls: list[tuple[int, list]] = []

    def fake_transfer(
        block_ids: object,
        memory_objs: list,
        **kwargs: object,
    ) -> None:
        transfer_calls.append((kwargs["object_group_id"], list(memory_objs)))

    cache_context.transfer_object_group.side_effect = fake_transfer
    monkeypatch.setattr(driven_mod, "downsample_and_stage_block_ids", lambda cc, b: b)
    monkeypatch.setattr(driven_mod, "submit_callback_to_stream", lambda *a, **k: None)
    monkeypatch.setattr(driven_mod, "torch_dev", MagicMock())
    monkeypatch.setattr(driven_mod, "Event", MagicMock())

    return module, ctx, read_calls


def test_off_mode_retrieve_loads_l2_at_retrieve_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off-mode RETRIEVE defers the L2 load into the retrieve call."""
    module, ctx, read_calls = _off_retrieve_module(monkeypatch, {"g0c0": 0, "g0c1": 0})
    _handle, hit = module.retrieve(
        key=_worker_key(2),
        instance_id=1,
        gpu_block_ids=[[1, 2]],
        event_ipc_handle=b"x",
    )
    assert hit is True
    module._deferred_loader.load.assert_called_once()
    loader_args = module._deferred_loader.load.call_args.args
    assert loader_args[0] == 1
    assert loader_args[2] == [0]
    # The load happened before the read loop: the read then proceeds.
    assert read_calls == [["g0c0", "g0c1"]]


def test_off_mode_retrieve_load_failure_returns_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, ctx, read_calls = _off_retrieve_module(monkeypatch, None)
    _handle, hit = module.retrieve(
        key=_worker_key(2),
        instance_id=1,
        gpu_block_ids=[[1, 2]],
        event_ipc_handle=b"x",
    )
    assert hit is False
    assert read_calls == []
    ctx.storage_manager.prepare_read_completion.assert_not_called()


# ---------------------------------------------------------------------------
# 8. Lock balance in query-only mode
# ---------------------------------------------------------------------------


def test_failed_retrieve_claims_deferred_owners_first() -> None:
    """A failed RETRIEVE after a deferred load releases that load's locks.

    The legacy lookup-era release must not run in query-only mode (its
    locks were never taken), so the deferred claim short-circuits it.
    """
    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)
    module._lookup_prefetch = False
    module._deferred_loader = MagicMock()

    ctx = MagicMock()
    module._ctx = ctx

    session = MagicMock()
    session.lookup_prefetch_enabled = False
    owners = {"g0c0": 0}
    session.claim_deferred_load_owners = MagicMock(return_value=owners)
    session.prepare_failed_retrieve_release = MagicMock(return_value=None)
    ctx.session_manager.get.return_value = session

    key = _worker_key()
    module._release_failed_retrieve_locks(key, 1)

    session.claim_deferred_load_owners.assert_called_once_with(1, key)
    finish_args = ctx.storage_manager.finish_read_prefetched.call_args
    assert finish_args.args[0] == ["g0c0"]
    assert finish_args.kwargs["read_locks"] == 1
    assert finish_args.kwargs["l1_owners"] == owners
    session.prepare_failed_retrieve_release.assert_not_called()
