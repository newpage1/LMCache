# SPDX-License-Identifier: Apache-2.0
"""Deferred L2 loads for RETRIEVE when lookup prefetch is disabled.

When the server runs with ``lookup_prefetch=False``, LOOKUP reports the
L1+L2 hit set and retains the probe's pins (metadata-only: L1 read
reservations and L2 pins, no data movement).  The worker's RETRIEVE then
owes the L2 -> L1 data movement itself, and this module performs it: it
claims the retained pins, submits one prefetch task for the retrieve's
in-window object groups, waits under the configured deadline, verifies the
required key set actually landed, and hands the resulting L1 read-lock
ownership to the session so the existing read paths (same as the on-mode
lookup-prefetch flow) can consume and release it.

The claimed pins are released on every exit of the load: the lookup
reported its hit set against them, and once the retrieve has run (or
failed) no other consumer exists.

Failure contract: any outcome other than a fully covered load returns
``None`` so the caller reports a miss and the engine recomputes -- never
partial data.  Locks taken by a failed load are released (partial: inline;
timeout: by the drain thread once the transfer completes, else by the L1
read-lock TTL).
"""

# Standard
import queue
import threading
from typing import Mapping

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
    PrefetchTaskSpec,
)
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.engine_context import (
    MPCacheServerContext,
    release_retained_lookup_pins,
)
from lmcache.v1.multiprocess.session import RetainedLookupPins, Session

logger = init_logger(__name__)

_DRAIN_WAIT_SECONDS = 0.5
"""Wait slice for the drain thread; small so close() stays responsive."""


class DeferredRetrieveLoader:
    """Loads L2 hits into L1 inside RETRIEVE (``lookup_prefetch=False``).

    One instance serves one transfer module.  ``load`` is synchronous and
    safe to call from a request-handler thread; the only background state is
    the drain thread that releases locks of loads abandoned by timeout.  The
    thread starts lazily on the first abandoned load, so on-mode (or
    no-abandon) servers run with zero extra threads.
    """

    def __init__(self, ctx: MPCacheServerContext, timeout_seconds: float) -> None:
        """Create the loader.

        Args:
            ctx: The shared MP server context (storage manager, sessions).
            timeout_seconds: Deadline for one deferred load; on expiry the
                load is abandoned to the drain thread and the retrieve
                reports a miss.
        """
        self._ctx = ctx
        self._timeout_seconds = timeout_seconds
        self._drain_queue: queue.Queue[tuple[PrefetchHandle, str] | None] = (
            queue.Queue()
        )
        self._drain_lock = threading.Lock()
        self._drain_thread: threading.Thread | None = None

    def load(
        self,
        instance_id: int,
        key: IPCCacheServerKey,
        group_ids: list[int],
        obj_keys_per_obj_group: list[list[ObjectKey]],
        group_windows: list[int],
        group_layout_descs: Mapping[int, MemoryLayoutDesc],
    ) -> dict[ObjectKey, int] | None:
        """Load the retrieve's in-window L2 hits into L1, or report a miss.

        Claims the lookup's retained pins on entry and releases them on
        every exit (success, failure, timeout, or authorization denial):
        the lookup reported its hit set against those pins, and this
        retrieve is the only consumer they were waiting for.

        Args:
            instance_id: The worker instance issuing the RETRIEVE; its
                deferred-lock ownership is recorded under this id.
            key: The RETRIEVE key (worker-scoped, full hit range).
            group_ids: Object group id of each entry of
                ``obj_keys_per_obj_group``, in the same order.
            obj_keys_per_obj_group: Chunk-ordered keys per object group the
                retrieve will read (``obj_keys_per_obj_group[g][c]`` is
                chunk ``c``'s key of group ``group_ids[g]``).
            group_windows: Sliding-window size per entry, aligned with
                ``obj_keys_per_obj_group``
                (``FULL_ATTENTION_WINDOW_CHUNKS`` for full attention).
            group_layout_descs: Layout per group id, used to build the
                prefetch spec rows.

        Returns:
            The L1 read-lock owners for every required key on full success,
            or ``None`` on partial coverage, timeout, authorization denial
            (query-only mode off, policy denial, or a superseded lookup),
            or error (all locks taken are released or handed to the drain
            thread).
        """
        session = self._ctx.session_manager.get(key.request_id)
        pins = session.claim_lookup_pins() if session is not None else None
        try:
            return self._load(
                instance_id,
                key,
                group_ids,
                obj_keys_per_obj_group,
                group_windows,
                group_layout_descs,
                session,
            )
        finally:
            if pins is not None:
                self._release_pins(pins)

    def release_lookup_pins(self, request_id: str) -> None:
        """Claim and release a request's retained lookup pins outside a load.

        A RETRIEVE that returns before calling :meth:`load` (no session, no
        layout descriptors) still consumes the lookup's pins: no other
        release path exists for them once the retrieve has given the range
        up.  A no-op when the session or the pins are already gone.

        Args:
            request_id: The request whose lookup pins should be released.
        """
        session = self._ctx.session_manager.get(request_id)
        if session is None:
            return
        pins = session.claim_lookup_pins()
        if pins is not None:
            self._release_pins(pins)

    def _load(
        self,
        instance_id: int,
        key: IPCCacheServerKey,
        group_ids: list[int],
        obj_keys_per_obj_group: list[list[ObjectKey]],
        group_windows: list[int],
        group_layout_descs: Mapping[int, MemoryLayoutDesc],
        session: Session | None,
    ) -> dict[ObjectKey, int] | None:
        """Perform the deferred load; :meth:`load` wraps the pin release.

        Args:
            instance_id: The worker instance issuing the RETRIEVE.
            key: The RETRIEVE key (worker-scoped, full hit range).
            group_ids: Object group ids aligned with
                ``obj_keys_per_obj_group``.
            obj_keys_per_obj_group: Chunk-ordered keys per object group the
                retrieve will read.
            group_windows: Sliding-window size per entry, aligned with
                ``obj_keys_per_obj_group``.
            group_layout_descs: Layout per group id.
            session: The session fetched by :meth:`load` before claiming
                the pins (re-fetched after the load below).

        Returns:
            The L1 read-lock owners on full success, else ``None`` (see
            :meth:`load`).
        """
        required = _required_keys(obj_keys_per_obj_group, group_windows)
        if not required:
            # No in-window keys: nothing can be served, so a miss.
            return None

        # A deferred load may only run for the lookup this retrieve came
        # from: query-only mode, policy allowed, and the retrieve range
        # inside the lookup's range.  The returned lookup generation is
        # validated again at adoption time, so a lookup that superseded
        # this one invalidates the load after it completes.
        authorization = (
            session.authorize_deferred_load(key) if session is not None else None
        )
        if authorization is None:
            logger.info(
                "Deferred L2 load for request %s (instance %d) is not "
                "authorized (lookup superseded, policy denied, or lookup "
                "prefetch enabled); reporting a miss without loading",
                key.request_id,
                instance_id,
            )
            return None

        # One row per (object group, kv rank); the key is worker-scoped, so
        # every group contributes exactly one row here.
        rows = [
            GroupedObjectKeys(
                keys=keys,
                object_group_id=group_id,
                layout_desc=group_layout_descs[group_id],
                sliding_window_size=window,
            )
            for group_id, keys, window in zip(
                group_ids, obj_keys_per_obj_group, group_windows, strict=True
            )
            if keys
        ]

        # "prefix" fetch: a first miss cuts the row, matching both the
        # lookup-prefetch semantics and prefix-cache reuse.
        spec = PrefetchTaskSpec(
            key_groups=rows,
            fetching_policy="prefix",
        )
        owners: dict[ObjectKey, int] | None = None
        try:
            handle = self._ctx.storage_manager.submit_prefetch_task(
                spec, external_request_id=key.request_id
            )
            if not self._ctx.storage_manager.wait_prefetch_status(
                handle, self._timeout_seconds
            ):
                logger.warning(
                    "Deferred L2 load for request %s (instance %d) timed "
                    "out after %.1fs; abandoning to the drain thread",
                    key.request_id,
                    instance_id,
                    self._timeout_seconds,
                )
                # The drain thread releases the locks once the transfer
                # lands; if it never lands, the L1 read-lock TTL is the
                # backstop, as for abandoned lookup prefetches.
                self._abandon(handle, key.request_id)
                return None

            result = self._ctx.storage_manager.query_prefetch_status(handle)
            owners = result.l1_owners if result is not None else None
            if owners is None or set(owners) != required:
                hit_count = len(owners) if owners else 0
                logger.warning(
                    "Deferred L2 load for request %s (instance %d) covered "
                    "%d of %d required keys; releasing and reporting a miss",
                    key.request_id,
                    instance_id,
                    hit_count,
                    len(required),
                )
                if owners:
                    self._release_owners(owners)
                return None

            session = self._ctx.session_manager.get(key.request_id)
            if session is None:
                # The session ended while loading: nobody will read these
                # objects, so release immediately and let the engine
                # recompute the range.
                logger.warning(
                    "Deferred L2 load for request %s completed after "
                    "session end; releasing %d locks",
                    key.request_id,
                    len(owners),
                )
                self._release_owners(owners)
                return None
            if not session.adopt_deferred_load_owners(
                instance_id, key, owners, authorization
            ):
                # The lookup was superseded while the load ran: these
                # locks serve a stale hit set, so release them and let
                # the engine recompute the range.
                logger.warning(
                    "Deferred L2 load for request %s (instance %d) raced a "
                    "newer lookup; releasing %d locks",
                    key.request_id,
                    instance_id,
                    len(owners),
                )
                self._release_owners(owners)
                return None
            logger.info(
                "Deferred L2 load for request %s (instance %d) locked %d keys in L1",
                key.request_id,
                instance_id,
                len(owners),
            )
            return owners
        except Exception:
            # The controller may have locked objects before failing; the
            # handle is unknown here, so release anything we already hold
            # and let the rest expire by TTL.
            logger.exception(
                "Deferred L2 load for request %s (instance %d) failed",
                key.request_id,
                instance_id,
            )
            if owners:
                self._release_owners(owners)
            return None

    def close(self) -> None:
        """Stop the drain thread.

        Loads still in flight are left to the L1 read-lock TTL.  With no
        abandoned load the thread was never started and this is a no-op.
        """
        with self._drain_lock:
            thread = self._drain_thread
            if thread is not None:
                self._drain_queue.put(None)
        if thread is not None:
            thread.join(timeout=2.0)

    def _abandon(self, handle: PrefetchHandle, request_id: str) -> None:
        """Hand a timed-out load to the drain thread.

        Args:
            handle: The prefetch handle of the abandoned task.
            request_id: The request the load belonged to (for logging).
        """
        with self._drain_lock:
            if self._drain_thread is None:
                self._drain_thread = threading.Thread(
                    target=self._drain_loop,
                    name="deferred-retrieve-drain",
                    daemon=True,
                )
                self._drain_thread.start()
        self._drain_queue.put((handle, request_id))

    def _release_pins(self, pins: RetainedLookupPins) -> None:
        """Release the lookup pins this load consumed.

        Args:
            pins: The pin record claimed from the request's session; the
                single claim makes this release exactly once.
        """
        try:
            release_retained_lookup_pins(self._ctx, pins)
        except Exception:
            logger.exception(
                "Releasing a request's retained lookup pins failed; the "
                "L1 pins expire by the read-lock TTL and the L2 pins stay "
                "until the adapter closes",
            )

    def _release_owners(self, owners: dict[ObjectKey, int]) -> None:
        """Release one read lock per owned key.

        Args:
            owners: The owners map returned by the prefetch controller.
        """
        self._ctx.storage_manager.finish_read_prefetched(
            list(owners), read_locks=1, l1_owners=owners
        )

    def _drain_loop(self) -> None:
        """Release the locks of abandoned loads once they complete."""
        while True:
            item = self._drain_queue.get()
            if item is None:
                return
            handle, request_id = item
            try:
                self._drain_one(handle, request_id)
            except Exception:
                logger.exception(
                    "Drain of abandoned deferred load for request %s "
                    "failed; its L1 read locks expire by TTL",
                    request_id,
                )

    def _drain_one(self, handle: PrefetchHandle, request_id: str) -> None:
        """Wait out one abandoned load and release its locks.

        Args:
            handle: The prefetch handle of the abandoned task.
            request_id: The request the load belonged to (for logging).
        """
        waited = 0.0
        while waited < self._timeout_seconds:
            if self._ctx.storage_manager.wait_prefetch_status(
                handle, _DRAIN_WAIT_SECONDS
            ):
                result = self._ctx.storage_manager.query_prefetch_status(handle)
                owners = result.l1_owners if result is not None else None
                if owners:
                    self._release_owners(owners)
                logger.warning(
                    "Drained abandoned deferred load for request %s: released %d locks",
                    request_id,
                    len(owners) if owners else 0,
                )
                return
            waited += _DRAIN_WAIT_SECONDS
        logger.error(
            "Abandoned deferred load for request %s never completed; its "
            "L1 read locks expire by TTL",
            request_id,
        )


def _required_keys(
    obj_keys_per_obj_group: list[list[ObjectKey]],
    group_windows: list[int],
) -> set[ObjectKey]:
    """The in-window keys each group must have present after the load.

    Args:
        obj_keys_per_obj_group: Chunk-ordered keys per object group.
        group_windows: Sliding-window size per entry, aligned with
            ``obj_keys_per_obj_group`` (``FULL_ATTENTION_WINDOW_CHUNKS``
            for full attention).

    Returns:
        The set of keys a fully covered load must lock: every in-window
        key of every group, under the same trailing-suffix rule the
        retrieve's per-group chunk skipping applies.
    """
    required: set[ObjectKey] = set()
    for keys, window in zip(obj_keys_per_obj_group, group_windows, strict=True):
        skip = (
            0 if window == FULL_ATTENTION_WINDOW_CHUNKS else max(0, len(keys) - window)
        )
        required.update(keys[skip:])
    return required
