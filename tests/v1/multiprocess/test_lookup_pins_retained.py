# SPDX-License-Identifier: Apache-2.0
"""Tests for retained lookup pins in query-only mode (``lookup_prefetch=False``).

A query-only ``LOOKUP`` reports the hit set it probed without moving any
data.  These tests pin the pin-retention contract: the probe's L1 read
reservations and L2 lookup pins stay held until the request's ``RETRIEVE``
consumes the hit set, every release path is exactly-once, and a
prefetching (``lookup_prefetch=True``) lookup retains nothing.
"""

# Standard
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

# Third Party

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import DEFAULT_SHARD_REPLICATION_DESC
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.multiprocess.modules.deferred_retrieve import (
    DeferredRetrieveLoader,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import Session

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


def _bitmap(n_chunks: int, *hits: int) -> Bitmap:
    bm = Bitmap(n_chunks)
    for index in hits:
        bm.set(index)
    return bm


class _PinStorage:
    """Storage-manager stand-in exposing the production method API.

    The real ``StorageManager`` exposes ``l1_managers()`` and
    ``l2_adapters()`` as methods; a fake with list attributes would hide
    attribute-style access, which crashes on the real object.
    """

    def __init__(self) -> None:
        self._l1_managers: list[Any] = []
        self._l2_adapters: list[Any] = []
        self.submit_prefetch_task = MagicMock(return_value=MagicMock())
        self.wait_prefetch_status = MagicMock(return_value=True)
        self.query_prefetch_status = MagicMock(return_value=MagicMock(l1_owners=None))
        # A real destroy listener sees a resolved query-only job whose
        # prefetch handle is empty; the real manager returns {} for those.
        self.abandon_prefetch_task = MagicMock(return_value={})
        self.finish_read_prefetched = MagicMock()

    def l1_managers(self) -> list:
        return list(self._l1_managers)

    def l2_adapters(self) -> list:
        return list(self._l2_adapters)

    def set_l1_managers(self, managers: list) -> None:
        self._l1_managers = list(managers)

    def set_l2_adapters(self, adapters: list) -> None:
        self._l2_adapters = list(adapters)


class _FakeL1Manager:
    """L1 manager whose probe reserves the first ``l1_hits`` keys."""

    def __init__(self, manager_id: int, l1_hits: int) -> None:
        self.l1_manager_id = manager_id
        self._l1_hits = l1_hits
        self.probed_keys: list[Any] = []
        self.finished: list[Any] = []

    def reserve_read(self, keys: list, num_readers: int) -> dict:
        self.probed_keys.append(list(keys))
        return {
            key: (
                (L1Error.SUCCESS, MagicMock())
                if i < self._l1_hits
                else (L1Error.KEY_NOT_EXIST, MagicMock())
            )
            for i, key in enumerate(keys)
        }

    def finish_read(self, keys: list, num_readers: int) -> None:
        self.finished.extend(keys)


class _FakeAdapter:
    """L2 adapter reporting the keys after ``l1_hits`` as its hits."""

    def __init__(self, n_chunks: int, l1_hits: int) -> None:
        self._bitmap = _bitmap(n_chunks, *range(l1_hits, n_chunks))
        self.unlocked: list[list] = []

    def submit_lookup_and_lock_task(self, keys: list, descs: object) -> int:
        return 1

    def query_lookup_and_lock_result(self, task_id: int) -> Bitmap:
        return self._bitmap

    def submit_unlock(self, keys: list) -> None:
        self.unlocked.append(list(keys))


def _pin_ctx(n_chunks: int) -> tuple:
    """Build an off-mode lookup context wired to a real session.

    Returns ``(ctx, session, manager, adapter)``.  The session manager's
    ``destroy_listeners`` is a real list, so the lookup module registers
    its destroy listener exactly as the production manager would.
    """
    ctx = MagicMock()
    ctx.storage_manager = _PinStorage()
    ctx.chunk_size = CHUNK_SIZE
    ctx.token_hasher.compute_packed_chunk_hashes.return_value = [
        bytes([i]) * 4 for i in range(n_chunks)
    ]
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry.find.return_value = MagicMock()
    ctx.layout_desc_registry.get_chunk_size.return_value = CHUNK_SIZE
    ctx.layout_desc_registry.get_token_hasher.return_value = ctx.token_hasher
    ctx.layout_desc_registry.find_shard_replication_desc.return_value = (
        DEFAULT_SHARD_REPLICATION_DESC
    )
    ctx.layout_desc_registry.find_group_layout_descs.return_value = {0: MagicMock()}
    ctx.layout_desc_registry.find_attn_desc.return_value = SimpleNamespace(
        num_chunks_in_sw=[-1], num_object_groups=1
    )
    ctx.session_manager.destroy_listeners = []
    session = Session(request_id="r", hasher=TokenHasher())
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    ctx.session_manager.remove.return_value = session

    manager = _FakeL1Manager(5, L1_HIT_CHUNKS)
    adapter = _FakeAdapter(n_chunks, L1_HIT_CHUNKS)
    ctx.storage_manager.set_l1_managers([manager])
    ctx.storage_manager.set_l2_adapters([(MagicMock(), adapter)])
    return ctx, session, manager, adapter


def _run_off_lookup(ctx: MagicMock, n_chunks: int) -> LookupModule:
    """Run one query-only lookup to completion and return its module."""
    module = LookupModule(ctx, lookup_prefetch=False)
    module.lookup(_make_key(n_chunks), 1)
    assert module.wait_prefetch_status("r", 5) == n_chunks * CHUNK_SIZE
    return module


def _assert_pins_released_once(
    ctx: MagicMock, manager: _FakeL1Manager, adapter: _FakeAdapter
) -> None:
    """Assert both tiers' retained pins were released exactly once."""
    storage = ctx.storage_manager
    assert storage.finish_read_prefetched.call_count == 1
    finish_args = storage.finish_read_prefetched.call_args
    assert finish_args.args[0] == manager.probed_keys[0][:L1_HIT_CHUNKS]
    assert finish_args.kwargs["read_locks"] == 1
    assert finish_args.kwargs["l1_owners"] == {
        key: manager.l1_manager_id for key in manager.probed_keys[0][:L1_HIT_CHUNKS]
    }
    assert adapter.unlocked == [manager.probed_keys[0][L1_HIT_CHUNKS:]]


def test_off_mode_lookup_retains_l1_and_l2_pins() -> None:
    """A query-only LOOKUP keeps its probe pins instead of releasing them."""
    n_chunks = 4
    ctx, _session, manager, adapter = _pin_ctx(n_chunks)
    module = _run_off_lookup(ctx, n_chunks)
    try:
        # Nothing releases the probe's pins at lookup time: they wait for
        # the RETRIEVE that consumes the hit set.
        assert manager.finished == []
        assert adapter.unlocked == []
        ctx.storage_manager.finish_read_prefetched.assert_not_called()
        ctx.storage_manager.submit_prefetch_task.assert_not_called()
    finally:
        module.close()


def test_retrieve_load_releases_pins_on_success() -> None:
    """A successful deferred RETRIEVE load consumes the retained pins."""
    n_chunks = 4
    ctx, _session, manager, adapter = _pin_ctx(n_chunks)
    module = _run_off_lookup(ctx, n_chunks)
    try:
        keys = manager.probed_keys[0]
        ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
            l1_owners={key: manager.l1_manager_id for key in keys}
        )
        loader = DeferredRetrieveLoader(ctx, 0.2)
        result = loader.load(
            7, _worker_key(n_chunks), [0], [keys], [-1], {0: MagicMock()}
        )

        assert result == {key: manager.l1_manager_id for key in keys}
        _assert_pins_released_once(ctx, manager, adapter)
    finally:
        module.close()


def test_retrieve_load_releases_pins_on_timeout() -> None:
    """A timed-out deferred load still releases the retained pins."""
    n_chunks = 4
    ctx, _session, manager, adapter = _pin_ctx(n_chunks)
    module = _run_off_lookup(ctx, n_chunks)
    loader: DeferredRetrieveLoader | None = None
    try:
        ctx.storage_manager.wait_prefetch_status.return_value = False
        keys = manager.probed_keys[0]
        loader = DeferredRetrieveLoader(ctx, 0.2)
        result = loader.load(
            7, _worker_key(n_chunks), [0], [keys], [-1], {0: MagicMock()}
        )

        assert result is None
        _assert_pins_released_once(ctx, manager, adapter)
    finally:
        module.close()
        if loader is not None:
            loader.close()


def test_retrieve_load_releases_pins_on_partial_coverage() -> None:
    """An under-covering deferred load fails but still releases the pins."""
    n_chunks = 4
    ctx, _session, manager, adapter = _pin_ctx(n_chunks)
    module = _run_off_lookup(ctx, n_chunks)
    try:
        keys = manager.probed_keys[0]
        # Only the first in-window key is covered by the failed load.
        ctx.storage_manager.query_prefetch_status.return_value = MagicMock(
            l1_owners={keys[0]: manager.l1_manager_id}
        )
        loader = DeferredRetrieveLoader(ctx, 0.2)
        result = loader.load(
            7, _worker_key(n_chunks), [0], [keys], [-1], {0: MagicMock()}
        )

        assert result is None
        # The failed load releases its own partial coverage first, then the
        # retained pins; both exactly once, in that order.
        storage = ctx.storage_manager
        calls = storage.finish_read_prefetched.call_args_list
        assert len(calls) == 2
        assert calls[0].args[0] == [keys[0]]
        assert calls[1].args[0] == keys[:L1_HIT_CHUNKS]
        assert calls[1].kwargs["read_locks"] == 1
        assert calls[1].kwargs["l1_owners"] == {
            key: manager.l1_manager_id for key in keys[:L1_HIT_CHUNKS]
        }
        assert adapter.unlocked == [keys[L1_HIT_CHUNKS:]]
    finally:
        module.close()


def test_lookup_retry_supersedes_and_releases_previous_pins() -> None:
    """A retried LOOKUP releases the pins the superseded lookup held."""
    n_chunks = 4
    ctx, _session, manager, adapter = _pin_ctx(n_chunks)
    module = _run_off_lookup(ctx, n_chunks)
    try:
        # The retry supersedes the first lookup: its RETRIEVE will never
        # arrive, so the stale pins are released before the new probe runs.
        module.lookup(_make_key(n_chunks), 1)
        assert module.wait_prefetch_status("r", 5) == n_chunks * CHUNK_SIZE

        _assert_pins_released_once(ctx, manager, adapter)
        # The retry's own pins are retained again, not released.
        assert manager.finished == []
        assert len(adapter.unlocked) == 1
    finally:
        module.close()


def test_session_destroy_releases_pins_idempotently() -> None:
    """Session teardown releases the retained pins exactly once."""
    n_chunks = 4
    ctx, session, manager, adapter = _pin_ctx(n_chunks)
    module = _run_off_lookup(ctx, n_chunks)
    try:
        listeners = ctx.session_manager.destroy_listeners
        assert listeners
        for listener in listeners:
            listener(session)
        _assert_pins_released_once(ctx, manager, adapter)

        # Re-running the destroy listeners releases nothing more: the
        # claim is exhausted and stays exhausted.
        for listener in listeners:
            listener(session)
        assert ctx.storage_manager.finish_read_prefetched.call_count == 1
        assert len(adapter.unlocked) == 1
    finally:
        module.close()


def test_release_lookup_pins_outside_load_is_idempotent() -> None:
    """The early-return release path works without a load and only once."""
    n_chunks = 4
    ctx, _session, manager, adapter = _pin_ctx(n_chunks)
    module = _run_off_lookup(ctx, n_chunks)
    try:
        loader = DeferredRetrieveLoader(ctx, 0.2)
        loader.release_lookup_pins("r")
        _assert_pins_released_once(ctx, manager, adapter)

        loader.release_lookup_pins("r")
        assert ctx.storage_manager.finish_read_prefetched.call_count == 1
        assert len(adapter.unlocked) == 1

        # A missing session is a no-op, not an error.
        ctx.session_manager.get.return_value = None
        loader.release_lookup_pins("r")
    finally:
        module.close()


def test_on_mode_lookup_retains_no_pins() -> None:
    """A prefetching lookup keeps today's behavior: no pins to retain."""
    n_chunks = 4
    ctx, session, manager, adapter = _pin_ctx(n_chunks)
    module = LookupModule(ctx)
    try:
        module.lookup(_make_key(n_chunks), 1)
        assert ctx.storage_manager.submit_prefetch_task.called
        assert session.claim_lookup_pins() is None
        assert manager.finished == []
        assert adapter.unlocked == []
    finally:
        module.close()
