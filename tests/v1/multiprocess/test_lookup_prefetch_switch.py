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
import logging
import math
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    PrepareRetrieveResponse,
)
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    MemoryLayoutDesc,
    PrefetchResult,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import parse_args as parse_distributed_args
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.config import (
    MPServerConfig,
    add_mp_server_args,
    parse_args_to_mp_server_config,
)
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
from lmcache.v1.multiprocess.modules.server_transfer import InlineTransferStrategy
from lmcache.v1.multiprocess.session import Session
from tests.v1.distributed.utils import ROUND_ROBIN_WRITE_POLICY, single_row_spec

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
    )


class _MethodApiStorage:
    """Storage-manager stand-in exposing the production method API.

    The real ``StorageManager`` exposes ``l1_managers()`` and
    ``l2_adapters()`` as methods. A fake with list attributes would hide
    attribute-style access, which raises ``TypeError: 'method' object is
    not iterable`` on the real object.
    """

    def __init__(self) -> None:
        self._l1_managers: list = []
        self._l2_adapters: list = []
        self.submit_prefetch_task = MagicMock()
        self.wait_prefetch_status = MagicMock(return_value=True)
        # Mirror ``StorageManager.query_prefetch_status``: the empty-job
        # handle (-1) resolves to an empty result, any real handle is
        # still in flight.
        self.query_prefetch_status = MagicMock(
            side_effect=lambda handle: (
                PrefetchResult(hit_cells=[], l1_hit_cells=[], l2_hit_cells=[])
                if handle.prefetch_request_id == -1
                else None
            )
        )
        self.finish_read_prefetched = MagicMock()
        self.touch_cached_keys = MagicMock()

    def l1_managers(self) -> list:
        return list(self._l1_managers)

    def l2_adapters(self) -> list:
        return list(self._l2_adapters)

    def set_l1_managers(self, managers: list) -> None:
        self._l1_managers = list(managers)

    def set_l2_adapters(self, adapters: list) -> None:
        self._l2_adapters = list(adapters)


def _lookup_ctx(n_chunks: int) -> MagicMock:
    """Build a MagicMock lookup context with one full-attention group."""
    ctx = MagicMock()
    ctx.storage_manager = _MethodApiStorage()
    ctx.chunk_size = CHUNK_SIZE
    ctx.token_hasher.compute_packed_chunk_hashes.return_value = [
        bytes([i]) * 4 for i in range(n_chunks)
    ]
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry.find.return_value = MagicMock()
    ctx.layout_desc_registry.get_chunk_size.return_value = CHUNK_SIZE
    # ``lookup()`` fetches the hasher from the layout registry on this tree.
    ctx.layout_desc_registry.get_token_hasher.return_value = ctx.token_hasher
    ctx.layout_desc_registry.find_shard_replication_desc.return_value = (
        DEFAULT_SHARD_REPLICATION_DESC
    )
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


def _end_metadata(ctx: MagicMock) -> dict:
    """Return the metadata of the last published MP_LOOKUP_PREFETCH_END."""
    for call in reversed(ctx.event_bus.publish.call_args_list):
        event = call.args[0]
        if event.event_type is EventType.MP_LOOKUP_PREFETCH_END:
            return event.metadata
    raise AssertionError("no MP_LOOKUP_PREFETCH_END event was published")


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


def test_cli_lookup_query_timeout_parsed() -> None:
    config = _parse_mp(["--lookup-query-timeout-seconds", "2.5"])
    assert config.lookup_query_timeout_seconds == 2.5
    assert MPServerConfig().lookup_query_timeout_seconds == 30.0


@pytest.mark.parametrize(
    "value",
    [0, -1.0, float("inf"), float("nan"), "30", True],
)
def test_lookup_query_timeout_rejects_invalid(value: object) -> None:
    with pytest.raises(ValueError, match="lookup_query_timeout_seconds"):
        MPServerConfig(lookup_query_timeout_seconds=value)


def test_blend_engine_rejects_query_only_lookup() -> None:
    """CacheBlend has no query-only lookup path, so refuse the combination."""
    with pytest.raises(ValueError, match="blend"):
        MPServerConfig(lookup_prefetch=False, engine_type="blend")
    # Blend with prefetching lookups keeps today's behavior.
    assert MPServerConfig(lookup_prefetch=True, engine_type="blend").lookup_prefetch


def test_cli_blend_engine_rejects_no_lookup_prefetch() -> None:
    with pytest.raises(ValueError, match="blend"):
        _parse_mp(["--no-lookup-prefetch", "--engine-type", "blend"])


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
    assert spec.key_groups[0].num_kv_readers == 1
    with module._prefetch_job_lock:
        job = module._prefetch_jobs["r"]
    assert job.query_state is None
    module.close()


def test_off_mode_lookup_resolves_hit_set_from_probe() -> None:
    """The query-only probe reports the L1+L2 hit set and retains its pins."""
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
    ctx.storage_manager.set_l1_managers([manager])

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
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])

    module = LookupModule(ctx, lookup_prefetch=False)
    module.lookup(_make_key(n_chunks), 1)
    assert module.wait_prefetch_status("r", 5) == n_chunks * CHUNK_SIZE
    module.close()

    # The probe's pins stay held: the RETRIEVE that consumes the hit set
    # releases them (L1 reservation kept, no L2 unlock yet).
    assert finished == []
    assert unlocked == []
    session = ctx.session_manager.get_or_create.return_value
    session_retain = ctx.session_manager.get.return_value
    session_retain.record_lookup_pins.assert_called_once()
    # No prefetch task ever moved data.
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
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
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])
    module = LookupModule(ctx, lookup_prefetch=False)
    module.lookup(_make_key(4), 1)
    assert module.wait_prefetch_status("r", 5) == 0
    module.close()


def _make_key_for(request_id: str, n_chunks: int = 4) -> IPCCacheServerKey:
    n_tokens = n_chunks * CHUNK_SIZE
    return IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=range(n_tokens),
        start=0,
        end=n_tokens,
        request_id=request_id,
    )


class _ExplodingBitmap:
    """Bitmap whose reads fail after the first hit, mid probe loop."""

    def __init__(self, fail_at: int) -> None:
        self._fail_at = fail_at

    def test(self, index: int) -> bool:
        if index == self._fail_at:
            raise RuntimeError("bitmap read failed")
        return index == 0


def test_probe_unlocks_pins_when_reading_the_bitmap_fails() -> None:
    """A probe failure after pinning still unlocks the pinned keys."""
    ctx = _lookup_ctx(4)
    ctx.storage_manager.set_l1_managers([])
    adapter = MagicMock()
    unlocked: list[list[object]] = []
    adapter.submit_lookup_and_lock_task.return_value = 9
    adapter.query_lookup_and_lock_result.return_value = _ExplodingBitmap(1)
    adapter.submit_unlock.side_effect = lambda keys: unlocked.append(list(keys))
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])

    module = LookupModule(ctx, lookup_prefetch=False)
    module.lookup(_make_key(4), 1)
    assert module.wait_prefetch_status("r", 5) == 0
    module.close()

    assert len(unlocked) == 1
    assert len(unlocked[0]) == 1


def test_probe_unlock_failure_is_logged_not_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failing unlock during probe cleanup is logged; the result degrades."""
    ctx = _lookup_ctx(4)
    ctx.storage_manager.set_l1_managers([])
    adapter = MagicMock()
    adapter.submit_lookup_and_lock_task.return_value = 11
    adapter.query_lookup_and_lock_result.return_value = _ExplodingBitmap(1)
    adapter.submit_unlock.side_effect = RuntimeError("unlock down")
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])

    # lmcache module loggers set propagate=False (see
    # lmcache/logging.py), so pytest's root-level caplog handler never sees
    # them; attach its handler to this module's logger directly.
    lookup_logger = logging.getLogger("lmcache.v1.multiprocess.modules.lookup")
    lookup_logger.addHandler(caplog.handler)
    module = LookupModule(ctx, lookup_prefetch=False)
    try:
        module.lookup(_make_key(4), 1)
        assert module.wait_prefetch_status("r", 5) == 0
    finally:
        module.close()
        lookup_logger.removeHandler(caplog.handler)

    assert "L2 probe unlock failed" in caplog.text


def test_probe_deadline_misses_and_frees_workers() -> None:
    """A never-completing adapter costs one deadline; workers stay reusable."""
    ctx = _lookup_ctx(4)
    ctx.storage_manager.set_l1_managers([])
    adapter = MagicMock()
    adapter.submit_lookup_and_lock_task.return_value = 13
    adapter.query_lookup_and_lock_result.return_value = None
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])

    module = LookupModule(ctx, lookup_prefetch=False, lookup_query_timeout_seconds=0.05)
    # More probes than query workers: a leaked worker would stall the run.
    for index in range(6):
        request_id = f"r{index}"
        module.lookup(_make_key_for(request_id), 1)
        assert module.wait_prefetch_status(request_id, 5) == 0
    module.close()


def test_end_session_cancels_running_probe_and_drops_job() -> None:
    """END_SESSION cancels an in-flight probe and removes its job record."""
    ctx = _lookup_ctx(4)
    ctx.storage_manager.set_l1_managers([])
    adapter = MagicMock()
    adapter.submit_lookup_and_lock_task.return_value = 17
    adapter.query_lookup_and_lock_result.return_value = None
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])

    module = LookupModule(ctx, lookup_prefetch=False, lookup_query_timeout_seconds=5.0)
    module.lookup(_make_key(4), 1)
    with module._prefetch_job_lock:
        job = module._prefetch_jobs["r"]
    module.end_session("r")

    assert job.query_state is not None
    assert job.query_state.cancel.is_set()
    with module._prefetch_job_lock:
        assert "r" not in module._prefetch_jobs

    # A healthy follow-up lookup still completes: the cancelled worker
    # returned to the pool instead of waiting out its deadline.
    adapter.query_lookup_and_lock_result.return_value = _bitmap(4, 0)
    module.lookup(_make_key_for("r2"), 1)
    assert module.wait_prefetch_status("r2", 5) == CHUNK_SIZE
    module.close()


def test_denied_lookup_in_off_mode_reports_miss_without_prefetch() -> None:
    """Deny x query-only: the policy short-circuits before any probe or pin."""
    ctx = _lookup_ctx(4)
    ctx.event_bus.has_subscribers.return_value = True
    adapter = MagicMock()
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])
    policy = MagicMock()
    policy.should_load.return_value = False

    module = LookupModule(ctx, policy, lookup_prefetch=False)
    module.lookup(_make_key(4), 1)

    assert module.wait_prefetch_status("r", 5) == 0
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    adapter.submit_lookup_and_lock_task.assert_not_called()
    metadata = _end_metadata(ctx)
    assert metadata["early_exit_reason"] == "load_policy_recompute"
    assert metadata["lookup_prefetch"] is False
    assert metadata["lookup_locks_held"] is False
    module.close()


def test_on_mode_early_exit_reports_false_lock_flags() -> None:
    """Early exits report explicit False flags even with prefetch enabled."""
    ctx = _lookup_ctx(4)
    ctx.event_bus.has_subscribers.return_value = True
    module = LookupModule(ctx)
    # start == end: everything is engine-covered, nothing to prefetch.
    n_tokens = 4 * CHUNK_SIZE
    key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=range(n_tokens),
        start=n_tokens,
        end=n_tokens,
        request_id="r",
    )
    module.lookup(key, 1)

    # The engine-covered prefix still reports as the hit.
    assert module.wait_prefetch_status("r", 5) == 4 * CHUNK_SIZE
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    metadata = _end_metadata(ctx)
    assert metadata["lookup_prefetch"] is False
    assert metadata["lookup_locks_held"] is False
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
    generation = session.authorize_deferred_load(key)
    assert generation is not None
    assert session.adopt_deferred_load_owners(7, key, owners, generation)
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
    generation = session.authorize_deferred_load(key)
    assert generation is not None
    session.adopt_deferred_load_owners(7, key, {"g0c0": 3}, generation)
    other = _worker_key(2)
    assert session.claim_deferred_load_owners(7, other) is None
    assert session.claim_deferred_load_owners(7, key) == {"g0c0": 3}


def test_session_discard_deferred_owners() -> None:
    session = _session_with_off_lookup()
    key = _worker_key()
    generation = session.authorize_deferred_load(key)
    assert generation is not None
    session.adopt_deferred_load_owners(7, key, {"g0c0": 3}, generation)
    session.discard_deferred_load_owners(7, key)
    assert session.claim_deferred_load_owners(7, key) is None


def test_session_adopt_rejects_stale_lookup_generation() -> None:
    """A load authorized by an older LOOKUP must not adopt into the new one."""
    session = _session_with_off_lookup()
    key = _worker_key()
    stale_generation = session.authorize_deferred_load(key)
    assert stale_generation is not None
    # A retried LOOKUP for the same request supersedes the earlier one.
    session.begin_lookup(_make_key(4), (-1,), lookup_prefetch_enabled=False)
    assert not session.adopt_deferred_load_owners(7, key, {"g0c0": 0}, stale_generation)
    assert session.claim_deferred_load_owners(7, key) is None


def test_session_authorize_deferred_load_rejects_denied_policy() -> None:
    """Policy denial is persisted and blocks a later deferred load."""
    session = Session(request_id="r", hasher=TokenHasher())
    session.begin_lookup(
        _make_key(4),
        (-1,),
        lookup_prefetch_enabled=False,
        policy_allowed=False,
    )
    assert session.authorize_deferred_load(_worker_key()) is None


def test_session_authorize_deferred_load_rejects_on_mode_lookup() -> None:
    """A prefetching lookup already pinned its own locks; nothing to defer."""
    session = Session(request_id="r", hasher=TokenHasher())
    session.begin_lookup(_make_key(4), (-1,), lookup_prefetch_enabled=True)
    assert session.authorize_deferred_load(_worker_key()) is None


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
    assert spec.key_groups[0].num_kv_readers == 1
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
    session = _session_with_off_lookup()
    ctx = _loader_ctx(session)
    ctx.storage_manager.wait_prefetch_status.return_value = True
    ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
        l1_owners={"g0c0": 0}
    )
    # The session ends between submit and completion.
    ctx.session_manager.get.side_effect = [session, None]
    loader = DeferredRetrieveLoader(ctx, 0.2)
    key = _worker_key()

    assert loader.load(7, key, [0], [["g0c0"]], [-1], {0: MagicMock()}) is None
    ctx.storage_manager.finish_read_prefetched.assert_called_once()


def test_loader_denied_policy_reports_miss_without_loading() -> None:
    """A denied lookup persists policy_allowed=False; RETRIEVE must not load."""
    session = Session(request_id="r", hasher=TokenHasher())
    session.begin_lookup(
        _make_key(4),
        (-1,),
        lookup_prefetch_enabled=False,
        policy_allowed=False,
    )
    ctx = _loader_ctx(session)
    loader = DeferredRetrieveLoader(ctx, 0.2)
    key = _worker_key()

    assert loader.load(7, key, [0], [["g0c0"]], [-1], {0: MagicMock()}) is None
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    ctx.storage_manager.finish_read_prefetched.assert_not_called()


def test_loader_stale_generation_releases_owners() -> None:
    """A load that raced a newer LOOKUP releases its locks and misses."""
    session = _session_with_off_lookup()
    ctx = _loader_ctx(session)
    ctx.storage_manager.wait_prefetch_status.return_value = True
    ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
        l1_owners={"g0c0": 0}
    )

    def _submit(*args: object, **kwargs: object) -> MagicMock:
        # The retried LOOKUP lands while the deferred load is in flight.
        session.begin_lookup(_make_key(4), (-1,), lookup_prefetch_enabled=False)
        return MagicMock()

    ctx.storage_manager.submit_prefetch_task.side_effect = _submit
    loader = DeferredRetrieveLoader(ctx, 0.2)

    result = loader.load(7, _worker_key(), [0], [["g0c0"]], [-1], {0: MagicMock()})
    assert result is None
    finish_args = ctx.storage_manager.finish_read_prefetched.call_args
    assert finish_args.args[0] == ["g0c0"]
    assert finish_args.kwargs["l1_owners"] == {"g0c0": 0}
    assert session.claim_deferred_load_owners(7, _worker_key()) is None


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
        cache_context=cache_context,
        model_name="m",
        chunk_size=256,
        event_backend=MagicMock(),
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


# ---------------------------------------------------------------------------
# 9. Strategy release accounting and engine-driven failure release
# ---------------------------------------------------------------------------


def test_inline_strategy_reports_each_group_it_released() -> None:
    """A late group failure reports the earlier groups' released keys."""
    import contextlib

    storage = MagicMock()
    read_ctxs = [
        contextlib.nullcontext([MagicMock(tensor=MagicMock())] * 2),
        # Second group is short: the strategy misses after reading group 0.
        contextlib.nullcontext([MagicMock(tensor=MagicMock())]),
    ]
    storage.read_prefetched_results.side_effect = read_ctxs
    strategy = InlineTransferStrategy(storage)
    released: list = []

    response = strategy.prepare_retrieve(
        key=_worker_key(4),
        instance_id=3,
        resolve_obj_keys=lambda key: [],
        group_keys=[["g0c0", "g0c1"], ["g0c2", "g0c3"], ["g0c4", "g0c5"]],
        released_keys=released,
    )

    assert response.success is False
    # Every lock the strategy released is reported -- the group it read and
    # the groups after the miss it released unread -- so the caller releases
    # exactly the remainder (group 1, short here) without a double release.
    assert released == ["g0c0", "g0c1", "g0c4", "g0c5"]
    released_calls = [c.args[0] for c in storage.finish_read_prefetched.call_args_list]
    assert released_calls == [["g0c0", "g0c1"], ["g0c4", "g0c5"]]


def test_engine_driven_prepare_failure_releases_deferred_remainder() -> None:
    """A strategy miss releases the deferred locks the strategy left pinned."""
    module = EngineDrivenTransferModule.__new__(EngineDrivenTransferModule)
    module._lookup_prefetch = False
    module._deferred_loader = MagicMock()
    owners = {"g0c0": 0, "g0c1": 0}
    module._deferred_loader.load.return_value = owners

    ctx = MagicMock()
    ctx.layout_desc_registry.find_group_layout_descs.return_value = {0: MagicMock()}
    module._ctx = ctx
    session = MagicMock()
    session.claim_deferred_load_owners.return_value = owners
    ctx.session_manager.get.return_value = session

    entry = SimpleNamespace(
        model_name="m",
        world_size=1,
        chunk_size=CHUNK_SIZE,
        metadata=SimpleNamespace(group_windows=(-1,)),
    )
    strategy = MagicMock()
    seen_released: list[list] = []

    def _prepare(**kwargs: object) -> PrepareRetrieveResponse:
        released_keys = kwargs["released_keys"]
        assert isinstance(released_keys, list)
        released_keys.append("g0c0")
        seen_released.append(list(released_keys))
        return PrepareRetrieveResponse(success=False, data=b"", context={})

    strategy.prepare_retrieve.side_effect = _prepare
    module._resolve_for_transfer = MagicMock(return_value=(entry, strategy))
    module._group_keys_for = MagicMock(return_value=[["g0c0", "g0c1"]])

    response = module.prepare_retrieve(key=_worker_key(2), instance_id=4)

    assert response.success is False
    assert seen_released == [["g0c0"]]
    session.claim_deferred_load_owners.assert_called_once()
    finish_args = ctx.storage_manager.finish_read_prefetched.call_args
    # Exactly once, and never the key the strategy already released.
    ctx.storage_manager.finish_read_prefetched.assert_called_once()
    assert finish_args.args[0] == ["g0c1"]
    assert finish_args.kwargs["read_locks"] == 1
    assert finish_args.kwargs["l1_owners"] == {"g0c1": 0}


def test_loader_sliding_window_group_fetches_only_required_tail() -> None:
    """SW/aux groups: the deferred load rows carry the window and the
    required set is only their in-window tail."""
    session = Session(request_id="r", hasher=TokenHasher())
    session.begin_lookup(_make_key(6), (-1, 3), lookup_prefetch_enabled=False)
    ctx = _loader_ctx(session)
    ctx.storage_manager.wait_prefetch_status.return_value = True
    full_keys = [f"g0c{c}" for c in range(6)]
    windowed_keys = [f"g1c{c}" for c in range(6)]
    required = dict.fromkeys(full_keys + windowed_keys[3:], 0)
    ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
        l1_owners=required
    )
    loader = DeferredRetrieveLoader(ctx, 0.2)

    result = loader.load(
        7,
        _worker_key(6),
        [0, 1],
        [full_keys, windowed_keys],
        [-1, 3],
        {0: MagicMock(), 1: MagicMock()},
    )

    assert result == required
    spec = ctx.storage_manager.submit_prefetch_task.call_args.args[0]
    assert spec.fetching_policy == "prefix"
    assert [group.sliding_window_size for group in spec.key_groups] == [-1, 3]
    assert [group.keys for group in spec.key_groups] == [full_keys, windowed_keys]


def test_loader_rejects_full_hits_for_a_windowed_group() -> None:
    """A windowed group must not adopt the whole row: only its tail serves."""
    session = Session(request_id="r", hasher=TokenHasher())
    session.begin_lookup(_make_key(6), (-1, 3), lookup_prefetch_enabled=False)
    ctx = _loader_ctx(session)
    ctx.storage_manager.wait_prefetch_status.return_value = True
    keys = [f"g1c{c}" for c in range(6)]
    ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
        l1_owners=dict.fromkeys(keys, 0)
    )
    loader = DeferredRetrieveLoader(ctx, 0.2)

    result = loader.load(7, _worker_key(6), [1], [keys], [3], {1: MagicMock()})

    assert result is None
    # The whole row is released, including the out-of-window prefix.
    finish_args = ctx.storage_manager.finish_read_prefetched.call_args
    assert set(finish_args.args[0]) == set(keys)


@pytest.mark.no_shared_allocator
def test_multi_l1_owner_completion_routes_each_key_to_its_owner(
    tmp_path: object,
) -> None:
    """Two L1s: owner capture and completion release return to each owner."""
    import json

    import torch

    from lmcache.v1.distributed.api import ObjectKey
    from lmcache.v1.distributed.storage_manager import StorageManager

    specs = [
        {"type": "DRAM", "tag": "a", "size_gb": 16384 / (1 << 30), "use_lazy": False},
        {"type": "DRAM", "tag": "b", "size_gb": 16384 / (1 << 30), "use_lazy": False},
    ]
    argv = ["--eviction-policy", "noop"]
    for spec in specs:
        argv += ["--l1-manager", json.dumps(spec)]
    config = parse_distributed_args(argv)
    config.write_policy = ROUND_ROBIN_WRITE_POLICY
    layout = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
    storage = StorageManager(config)
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "multi", 0) for i in range(2)]
    try:
        for index, obj_key in enumerate(keys):
            objects = storage.reserve_write([obj_key], layout)
            assert objects[obj_key].tensor is not None
            objects[obj_key].tensor.fill_(index + 1)
            owners = {obj_key: objects[obj_key].get_l1_manager()}
            storage.finish_write(list(objects), owners)

        handle = storage.submit_prefetch_task(
            single_row_spec(keys, layout, num_kv_readers=1)
        )
        assert storage.wait_prefetch_status(handle, 5)
        result = storage.query_prefetch_status(handle)
        assert result is not None
        owners = result.l1_owners
        # Round-robin placement: the two keys live in different L1s.
        assert len(set(owners.values())) == 2

        completion = storage.prepare_read_completion(keys, owners)
        assert {owner: set(group) for owner, group in completion} == {
            owner: {key for key, value in owners.items() if value == owner}
            for owner in set(owners.values())
        }
        storage.finish_read_by_owner(completion)

        assert storage.memcheck()
        statuses = storage.report_status()["l1_managers"]
        assert all(status["read_locked_count"] == 0 for status in statuses.values())
    finally:
        storage.close()


class _RealStorageFacade:
    """Real StorageManager behind its method API, plus one mock L2 adapter.

    ``StorageManager.l1_managers()`` / ``l2_adapters()`` are methods, so
    the probe must call them. b03 hit ``TypeError: 'method' object is not
    iterable`` when it iterated them as attributes and silently reported
    an all-miss; this facade plus a real L1 manager pins the call shape
    against the production object.
    """

    def __init__(self, storage: object, adapters: list) -> None:
        self._storage = storage
        self._adapters = list(adapters)
        self.submit_prefetch_task = MagicMock()

    def l1_managers(self) -> list:
        return list(self._storage.l1_managers())  # type: ignore[attr-defined]

    def l2_adapters(self) -> list:
        return list(self._adapters)

    def __getattr__(self, name: str) -> object:
        return getattr(object.__getattribute__(self, "_storage"), name)


@pytest.mark.no_shared_allocator
def test_off_mode_probe_reports_real_l1_and_l2_hits(
    tmp_path: object,
) -> None:
    """Query-only lookup against a real StorageManager finds L1 and L2 hits.

    The reported hit set is the sum of a real L1 read reservation and an
    L2 adapter's lookup bitmap; the probe retains both pins on the session
    until the request ends (END_SESSION releases them), and nothing is
    submitted for prefetch.
    """
    import json

    import torch

    from lmcache.v1.distributed.api import (
        ObjectKey,
        ipc_key_to_grouped_object_keys,
    )
    from lmcache.v1.distributed.storage_manager import StorageManager

    n_chunks = 2
    layout = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
    config = parse_distributed_args(
        [
            "--eviction-policy",
            "noop",
            "--l1-manager",
            json.dumps(
                {
                    "type": "DRAM",
                    "tag": "_default",
                    "size_gb": 16384 / (1 << 30),
                    "use_lazy": False,
                }
            ),
        ]
    )
    storage = StorageManager(config)
    adapter = MagicMock()
    adapter.submit_lookup_and_lock_task.return_value = 21
    # Only the second chunk exists in L2; the first is served by L1.
    adapter.query_lookup_and_lock_result.return_value = _bitmap(n_chunks, 1)

    module: LookupModule | None = None
    key = _make_key(n_chunks)
    hashes = [bytes([i]) * 4 for i in range(n_chunks)]
    attn_desc = SimpleNamespace(num_chunks_in_sw=[-1], num_object_groups=1)
    spec_keys = ipc_key_to_grouped_object_keys(
        key, hashes, [0], {0: layout}, attn_desc, DEFAULT_SHARD_REPLICATION_DESC
    )
    l1_key: ObjectKey = spec_keys[0].keys[0]

    try:
        objects = storage.reserve_write([l1_key], layout)
        assert objects[l1_key].tensor is not None
        objects[l1_key].tensor.fill_(7)
        storage.finish_write(list(objects), {l1_key: objects[l1_key].get_l1_manager()})

        ctx = _lookup_ctx(n_chunks)
        ctx.storage_manager = _RealStorageFacade(storage, [(MagicMock(), adapter)])
        ctx.event_bus.has_subscribers.return_value = True
        ctx.layout_desc_registry.find.return_value = layout
        ctx.layout_desc_registry.find_group_layout_descs.return_value = {0: layout}
        ctx.layout_desc_registry.find_attn_desc.return_value = attn_desc
        # A real session: the probe records its retained pins on it, and
        # END_SESSION must claim and release them.
        session = Session(request_id="r", hasher=TokenHasher())
        ctx.session_manager.get_or_create.return_value = session
        ctx.session_manager.get.return_value = session
        module = LookupModule(ctx, lookup_prefetch=False)
        module.lookup(key, 1)

        assert module.wait_prefetch_status("r", 5) == n_chunks * CHUNK_SIZE
        ctx.storage_manager.submit_prefetch_task.assert_not_called()
        # Pins retained: no unlock before the request ends, and the L1
        # read reservation is still held.
        adapter.submit_unlock.assert_not_called()
        statuses = storage.report_status()["l1_managers"]
        assert all(status["read_locked_count"] == 1 for status in statuses.values())

        metadata = _end_metadata(ctx)
        assert metadata["found_count"] == n_chunks
        assert metadata["l1_hit_keys"] == 1
        assert metadata["l2_hit_keys"] == 1
        assert metadata["lookup_locks_held"] is False

        # The session's destroy listener claims the retained pins: the L1
        # reservation and the L2 pin are both released exactly once.  (The
        # mock session manager has no real listener wiring, so invoke the
        # listener the way the real manager would on session teardown.)
        module._release_unconsumed_lookup(session)
        adapter.submit_unlock.assert_called_once()
        statuses = storage.report_status()["l1_managers"]
        assert all(status["read_locked_count"] == 0 for status in statuses.values())
        assert storage.memcheck()
    finally:
        storage.close()
        if module is not None:
            module.close()


# ---------------------------------------------------------------------------
# 10. Abandoned probes, superseded deferred loads, and strategy capability
# ---------------------------------------------------------------------------


class _LateLookupAdapter:
    """L2 adapter whose lookup result lands only after the probe deadline.

    While ``blocked`` is set, ``query_lookup_and_lock_result`` behaves like
    an adapter still running the task (``None``).  The test clears the flag
    after the probe timed out, so only the drain thread -- the abandoned
    task's single poller -- can consume the bitmap and unlock the pins.
    """

    def __init__(self, n_chunks: int, hit_index: int) -> None:
        self._bitmap = _bitmap(n_chunks, hit_index)
        self.blocked = threading.Event()
        self.blocked.set()
        self.keys: list[object] = []
        self.unlocked: list[list[object]] = []
        self.unlock_event = threading.Event()

    def submit_lookup_and_lock_task(self, keys: list[object], descs: object) -> int:
        self.keys = list(keys)
        return 99

    def query_lookup_and_lock_result(self, task_id: int) -> Bitmap | None:
        return None if self.blocked.is_set() else self._bitmap

    def submit_unlock(self, keys: list[object]) -> None:
        self.unlocked.append(list(keys))
        self.unlock_event.set()


def test_timed_out_probe_drains_late_pins_and_unlocks() -> None:
    """A probe that misses its deadline still unlocks the task's late pins."""
    ctx = _lookup_ctx(4)
    ctx.storage_manager.set_l1_managers([])
    adapter = _LateLookupAdapter(4, 2)
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])

    module = LookupModule(ctx, lookup_prefetch=False, lookup_query_timeout_seconds=0.2)
    try:
        module.lookup(_make_key(4), 1)
        # The deadline passes first: the lookup reports an all-miss.
        assert module.wait_prefetch_status("r", 5) == 0
        # The abandoned task then completes; the drain thread is its only
        # poller, and it unlocks exactly the key the bitmap reports as hit.
        adapter.blocked.clear()
        assert adapter.unlock_event.wait(timeout=5)
        # Exactly one unlock, exactly the key the bitmap reported as hit.
        assert adapter.unlocked == [[adapter.keys[2]]]
    finally:
        module.close()

    # The drain returned its worker: a later lookup still resolves.
    ctx2 = _lookup_ctx(4)
    ctx2.storage_manager.set_l1_managers([])
    quiet = MagicMock()
    quiet.submit_lookup_and_lock_task.return_value = 100
    # A prefix hit: the reported hit count folds contiguous chunks.
    quiet.query_lookup_and_lock_result.return_value = _bitmap(4, 0)
    ctx2.storage_manager.set_l2_adapters([(MagicMock(), quiet)])
    module2 = LookupModule(
        ctx2, lookup_prefetch=False, lookup_query_timeout_seconds=1.0
    )
    try:
        module2.lookup(_make_key_for("r3"), 1)
        assert module2.wait_prefetch_status("r3", 5) == CHUNK_SIZE
    finally:
        module2.close()


def test_begin_lookup_releases_superseded_deferred_owners() -> None:
    """A retried LOOKUP releases the deferred locks its RETRIEVE never claims."""
    session = _session_with_off_lookup()
    key = _worker_key()
    generation = session.authorize_deferred_load(key)
    assert generation is not None
    assert session.adopt_deferred_load_owners(7, key, {"g0c0": 0}, generation)

    ctx = _lookup_ctx(4)
    ctx.session_manager.get_or_create.return_value = session
    module = LookupModule(ctx, lookup_prefetch=False)
    try:
        module.lookup(_make_key(4), 1)
        ctx.storage_manager.finish_read_prefetched.assert_called_once()
        args, kwargs = ctx.storage_manager.finish_read_prefetched.call_args
        assert args[0] == ["g0c0"]
        assert kwargs == {"read_locks": 1, "l1_owners": {"g0c0": 0}}
        # The superseded claim went away with the replaced lookup identity.
        assert session.claim_deferred_load_owners(7, key) is None
    finally:
        module.close()


def test_session_authorize_rejects_retrieve_beyond_lookup_range() -> None:
    """A RETRIEVE that starts before the lookup range is not authorized."""
    session = Session(request_id="r", hasher=TokenHasher())
    session.begin_lookup(
        replace(_make_key(4), start=16),
        (-1,),
        lookup_prefetch_enabled=False,
    )
    beyond = replace(_worker_key(4), start=0, end=4 * CHUNK_SIZE)
    assert session.authorize_deferred_load(beyond) is None

    ctx = _loader_ctx(session)
    loader = DeferredRetrieveLoader(ctx, 0.2)
    assert loader.load(7, beyond, [0], [["g0c0"]], [-1], {0: MagicMock()}) is None
    ctx.storage_manager.submit_prefetch_task.assert_not_called()


def test_session_authorize_accepts_retrieve_inside_lookup_range() -> None:
    """A RETRIEVE inside the lookup range is authorized and adopts owners."""
    session = _session_with_off_lookup()
    inside = replace(_worker_key(4), start=16, end=4 * CHUNK_SIZE)
    generation = session.authorize_deferred_load(inside)
    assert generation is not None
    assert session.adopt_deferred_load_owners(7, inside, {"g0c0": 0}, generation)
    assert session.claim_deferred_load_owners(7, inside) == {"g0c0": 0}


class _LegacyStrategy:
    """A strategy that predates the ``released_keys`` accumulator."""

    def prepare_retrieve(
        self,
        key: object,
        instance_id: int,
        resolve_obj_keys: object,
        group_keys: object = None,
        group_first_chunk: object = (),
    ) -> PrepareRetrieveResponse:
        return PrepareRetrieveResponse(success=True, data=b"", context={})


def _engine_module_for(
    strategy: object, lookup_prefetch: bool
) -> tuple[EngineDrivenTransferModule, MagicMock]:
    module = EngineDrivenTransferModule.__new__(EngineDrivenTransferModule)
    module._lookup_prefetch = lookup_prefetch
    module._deferred_loader = MagicMock()
    module._deferred_loader.load.return_value = {"g0c0": 0}
    module._start_transfer = MagicMock()
    ctx = MagicMock()
    ctx.layout_desc_registry.find_group_layout_descs.return_value = {0: MagicMock()}
    module._ctx = ctx
    entry = SimpleNamespace(
        model_name="m",
        world_size=1,
        chunk_size=CHUNK_SIZE,
        metadata=SimpleNamespace(group_windows=(-1,)),
    )
    module._resolve_for_transfer = MagicMock(return_value=(entry, strategy))
    module._group_keys_for = MagicMock(return_value=[["g0c0"]])
    return module, ctx


def test_released_keys_capability_probe() -> None:
    """The probe accepts the in-repo strategy and rejects a legacy one."""
    from lmcache.v1.multiprocess.modules import engine_driven_transfer as edt

    assert edt._strategy_reports_released_keys(InlineTransferStrategy(MagicMock()))
    assert not edt._strategy_reports_released_keys(_LegacyStrategy())


def test_off_mode_legacy_strategy_reports_miss_without_loading() -> None:
    """Query-only mode fails closed instead of calling a legacy strategy."""
    module, ctx = _engine_module_for(_LegacyStrategy(), lookup_prefetch=False)
    response = module.prepare_retrieve(key=_worker_key(2), instance_id=4)
    assert response.success is False
    # Nothing was locked before the capability check, so nothing to release.
    module._deferred_loader.load.assert_not_called()
    ctx.storage_manager.finish_read_prefetched.assert_not_called()


def test_on_mode_never_passes_released_keys_to_strategy() -> None:
    """Prefetching mode keeps the legacy call shape for legacy strategies."""
    strategy = _LegacyStrategy()
    seen: list[dict] = []

    def _prepare(**kwargs: object) -> PrepareRetrieveResponse:
        seen.append(dict(kwargs))
        return PrepareRetrieveResponse(success=True, data=b"", context={})

    strategy.prepare_retrieve = _prepare  # type: ignore[method-assign]
    module, _ctx = _engine_module_for(strategy, lookup_prefetch=True)
    response = module.prepare_retrieve(key=_worker_key(2), instance_id=4)
    assert response.success is True
    assert len(seen) == 1
    assert "released_keys" not in seen[0]
