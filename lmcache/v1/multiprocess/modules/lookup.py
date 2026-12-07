# SPDX-License-Identifier: Apache-2.0
"""LookupModule: lookup, prefetch polling, and session lifecycle."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
import queue
import threading
import time

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import (
    DEFAULT_ATTN_WINDOW_DESC,
    AttnWindowDesc,
    ObjectKey,
    PrefetchHandle,
    PrefetchResult,
    PrefetchTaskSpec,
    ipc_key_to_grouped_object_keys,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.bitmap_ops.fold import fold_unfold_grouped
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.multiprocess.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.kv_load_policy import (
    DefaultKVLoadPolicy,
    KVLoadContext,
    KVLoadPolicy,
    create_kv_load_policy,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.token_codec import num_packed_tokens, unpack_token_ids
from lmcache.v1.multiprocess.token_hasher import TokenHasher

logger = init_logger(__name__)

# Stateless, so one instance can serve every LookupModule.
_DEFAULT_LOAD_POLICY = DefaultKVLoadPolicy({})

# Off-mode lookups probe L1/L2 on a small thread pool so the LOOKUP handler
# itself never blocks on L2 latency: a status RPC left unanswered for the MQ
# timeout marks the server unhealthy, so handlers must stay fast.
_LOOKUP_QUERY_WORKERS = 4
# Sleep between two ``query_lookup_and_lock_result`` polls in the query-only
# path; each poll is a cheap completed-task check on the adapter.
_LOOKUP_QUERY_POLL_SECONDS = 0.01
# Sleep between two polls of an abandoned (timed-out or cancelled) L2 probe.
# Slower than the probe poll: the drain thread is off the request path and
# only waits for the adapter's own task to finish.
_LOOKUP_DRAIN_POLL_SECONDS = 0.05


def _empty_query_result(num_rows: int, num_cols: int) -> PrefetchResult:
    """Build the all-miss fallback for a query-only lookup.

    Args:
        num_rows: Number of key groups (rows) in the lookup spec.
        num_cols: Keys per row (the request's chunk count).

    Returns:
        A ``PrefetchResult`` with every cell unset, so the lookup resolves
        as a miss and the engine recomputes the range.
    """
    return PrefetchResult(
        hit_cells=[Bitmap(num_cols) for _ in range(num_rows)],
        l1_hit_cells=[Bitmap(num_cols) for _ in range(num_rows)],
        l2_hit_cells=[Bitmap(num_cols) for _ in range(num_rows)],
    )


@dataclass
class _LookupQueryState:
    """Result slot for a query-only lookup (``lookup_prefetch=False``).

    The query thread assigns ``result`` and signals ``done`` last; the
    handler thread consumes both through ``_consume_prefetch_result``.
    ``cancel`` is set by ``end_session`` so an in-flight probe stops early
    (reporting an all-miss) and its worker thread returns to the pool.
    """

    done: threading.Event = field(default_factory=threading.Event)
    cancel: threading.Event = field(default_factory=threading.Event)
    result: PrefetchResult | None = None


def resolve_prefetched_obj_keys(
    ctx: MPCacheServerContext,
    key: IPCCacheServerKey,
    hit_chunks: int,
    locked_gids: tuple,
    group_windows: tuple[int, ...] | None = None,
) -> list[ObjectKey]:
    """Resolve the subset of a request range that lookup actually locked.

    ``key.worker_id=None`` resolves every KV rank for scheduler-owned cleanup.
    A worker-specific key resolves only that worker's shard (or one MLA reader
    share), which is required for per-instance RETRIEVE failure cleanup.
    """
    chunk_hashes = ctx.token_hasher.compute_packed_chunk_hashes(
        key.token_bytes, start=key.start, end=key.end
    )
    if not chunk_hashes:
        return []

    start_chunk = key.start // ctx.chunk_size
    end_chunk = start_chunk + len(chunk_hashes)
    if group_windows is None:
        group_windows = tuple(
            ctx.layout_desc_registry.find_attn_desc(
                key.model_name, key.world_size
            ).num_chunks_in_sw
        )

    obj_keys: list[ObjectKey] = []
    for group_idx, window in enumerate(group_windows):
        if locked_gids and group_idx not in locked_gids:
            continue
        if hit_chunks < 0:
            if window >= 0:
                continue
            lo, hi = start_chunk, end_chunk
        else:
            # Locked range per ``unfold``: the whole hit prefix for full
            # attention, its trailing ``window`` chunks otherwise.
            lo = 0 if window < 0 else max(0, hit_chunks - window)
            lo = max(lo, start_chunk)
            hi = min(hit_chunks, end_chunk)
        if lo >= hi:
            continue
        group_hashes = chunk_hashes[lo - start_chunk : hi - start_chunk]
        obj_keys.extend(ipc_key_to_object_keys(key, group_hashes, [group_idx])[0])
    return obj_keys


@dataclass
class _PrefetchJob:
    handle: PrefetchHandle
    # Sliding window of each submitted key row, in row order; empty when no
    # prefetch was submitted.
    row_windows: tuple[int, ...]
    request_id: str
    # Chunk-aligned tokens LMCache was asked to look up, past the engine-covered
    # prefix (hit-rate denominator); 0 on early exits.
    requested_tokens: int
    num_object_groups: int = 1
    attn_desc: AttnWindowDesc = DEFAULT_ATTN_WINDOW_DESC
    # First chunk of the looked-up range (``key.start``); chunks below it are
    # engine-covered and skipped, so the status offsets hits back to absolute.
    start_chunk: int = 0
    # Engine-held chunks below ``key.start``, reported as ``apc_covered_tokens``;
    # equals ``start_chunk`` except on a declined lookup, which offsets no hits.
    engine_covered_chunks: int = 0
    # Request-level view on every path: the whole prompt and the engine's own
    # prefix-cache hit from the ``engine_computed_tokens`` hint (0 without it).
    prompt_tokens: int = 0
    engine_hit_tokens: int = 0
    # Captured at lookup time so the ``MP_LOOKUP_PREFETCH_END`` event can
    # carry them as labels.  ``model_name`` lets dashboards slice hit rate
    # per model in multi-model deployments; ``cache_salt`` slices per
    # tenant / isolation domain (an empty string means no salt set).
    model_name: str = ""
    cache_salt: str = ""
    # Names the ``lookup()`` branch that returned before submitting a prefetch
    # task; empty on the normal path.
    early_exit_reason: str = ""
    # Explicit lock state, read by the END event's metadata: whether this
    # lookup moved L2 hits into L1 (``lookup_prefetch``) and whether it
    # holds L1 read locks on the request's behalf (``locks_held``).
    # Early-exit and query-only jobs never move or hold anything, so both
    # fields are False for them; metadata reads these fields directly
    # instead of inferring lock ownership from other job state.
    lookup_prefetch: bool = True
    locks_held: bool = True
    # Query-only mode (``lookup_prefetch=False``): carries the background
    # existence-probe result instead of a storage-manager prefetch task.
    # No L2->L1 data movement happens at lookup time for such jobs.
    query_state: _LookupQueryState | None = None


class LookupModule(DiscoverableModule):
    """Handles lookup, prefetch polling, lock release, and session lifecycle.

    Owns the prefetch-job bookkeeping (``_prefetch_jobs``) and exposes
    handlers for the LOOKUP, QUERY_PREFETCH_STATUS, FREE_LOOKUP_LOCKS, and
    END_SESSION request types.

    Args:
        ctx: Shared engine context providing storage manager, token hasher,
            session manager, event bus, layout descriptor registry, and
            chunk size.
        load_policy: Decides per lookup whether to serve the request or let
            the engine recompute it. Defaults to ``DefaultKVLoadPolicy``.
    """

    module_name = "lookup"

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build the lookup module; it applies to every configuration."""
        return cls(
            build_ctx.engine_context,
            create_kv_load_policy(
                build_ctx.mp_config.kv_load_policy,
                build_ctx.mp_config.runtime_plugin_config.extra_config,
            ),
            lookup_prefetch=build_ctx.mp_config.lookup_prefetch,
            lookup_query_timeout_seconds=build_ctx.mp_config.lookup_query_timeout_seconds,
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        load_policy: KVLoadPolicy = _DEFAULT_LOAD_POLICY,
        lookup_prefetch: bool = True,
        lookup_query_timeout_seconds: float = 30.0,
    ) -> None:
        self._ctx = ctx
        self._load_policy = load_policy
        self._lookup_prefetch = lookup_prefetch
        self._lookup_query_timeout_seconds = lookup_query_timeout_seconds
        # Created iff lookup_prefetch is disabled, so on-mode behavior (and
        # its resource footprint) is exactly the baseline's.
        self._query_executor: ThreadPoolExecutor | None = (
            None
            if lookup_prefetch
            else ThreadPoolExecutor(
                max_workers=_LOOKUP_QUERY_WORKERS,
                thread_name_prefix="mp-lookup-query",
            )
        )
        self._prefetch_jobs: dict[str, _PrefetchJob] = {}
        self._prefetch_job_lock = threading.Lock()
        # Drain bookkeeping for L2 probes abandoned on deadline or cancel.
        # The drain thread is the only poller of an abandoned task id
        # (``query_lookup_and_lock_result`` returns a task's bitmap exactly
        # once), so it can still unlock the pins that task takes when it
        # finally completes.  Created lazily: on-mode lookups never abandon
        # a probe, so they keep the baseline's thread footprint.
        self._drain_queue: queue.Queue[
            tuple[L2AdapterInterface, L2TaskId, list[ObjectKey], str] | None
        ] = queue.Queue()
        self._drain_lock = threading.Lock()
        self._drain_thread: threading.Thread | None = None
        self._setup_metrics()

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context. Exposed for testing only."""
        return self._ctx

    def report_status(self) -> dict[str, int]:
        """Return module-specific status information.

        Returns:
            Dictionary with the count of active prefetch jobs.
        """
        return {
            "active_prefetch_jobs": self._active_prefetch_count(),
        }

    def close(self) -> None:
        """Release resources owned by this module.

        Shuts down the query executor without waiting for in-flight probes:
        each probe releases its transient locks in its own ``finally``, and
        waiting would only delay server shutdown.  Queued probes that never
        run leave their jobs unresolved, which is fine while the server is
        going away.  Probe tasks already handed to the drain thread stay
        there: their adapter may still complete them, and the drain thread
        keeps polling while the adapter lives.
        """
        if self._query_executor is not None:
            self._query_executor.shutdown(wait=False, cancel_futures=True)
        with self._drain_lock:
            thread = self._drain_thread
            if thread is not None:
                self._drain_queue.put(None)
        if thread is not None:
            thread.join(timeout=2.0)

    # -----------------------------------------------------------------
    # Handlers
    # -----------------------------------------------------------------

    @request_handler(HandlerType.BLOCKING)
    def lookup(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
    ) -> None:
        """Submit a prefix lookup.

        Hashes the key, submits a prefetch task to the storage manager,
        and registers the job under ``key.request_id`` for later polling
        via query_prefetch_status. When the KV load policy declines the
        request, no prefetch is submitted and the job reports zero hits.

        With ``lookup_prefetch`` enabled (the default) this is exactly the
        baseline behavior. With it disabled, no prefetch task is submitted:
        a background probe reports the L1/L2 hit set, no L2->L1 data
        movement happens at lookup time, and RETRIEVE loads the hit range
        from L2 when the engine needs it.

        Args:
            key: Cache key with request_id embedded.
            tp_size: Legacy wire field; ignored (kept for payload arity).
        """
        model_name, world_size = key.model_name, key.world_size
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_REQUEST_START,
                session_id=key.request_id,
            )
        )
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_LOOKUP_PREFETCH_START,
                session_id=key.request_id,
            )
        )

        layout_desc = self._ctx.layout_desc_registry.find(model_name, world_size)
        if layout_desc is None:
            logger.error(
                "No GPU context found for model %s with world size %d during lookup!",
                model_name,
                world_size,
            )
            self._register_empty_prefetch_job(key, early_exit_reason="no_gpu_context")
            return

        num_kv_readers = key.require_num_kv_readers()

        chunk_hashes = self._ctx.token_hasher.compute_packed_chunk_hashes(
            key.token_bytes, end=key.end
        )
        if not chunk_hashes:
            self._register_empty_prefetch_job(
                key, early_exit_reason="empty_chunk_hashes"
            )
            return

        # Total chunk-aligned tokens submitted for lookup; surfaces as the
        # denominator of the L1+L2 token-level hit-rate via the
        # ``requested_tokens`` field on ``MP_LOOKUP_PREFETCH_END``.  Sub-chunk
        # trailing tokens are intentionally excluded — they cannot hit at
        # chunk granularity.
        requested_tokens = len(chunk_hashes) * self._ctx.chunk_size

        # Guard with has_subscribers() to avoid allocating the metadata dict
        # (including dtype/shape list comprehensions) when no subscriber is
        # listening (e.g. lookup hash logger is disabled).
        if self._ctx.event_bus.has_subscribers(EventType.MP_LOOKUP):
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_LOOKUP,
                    session_id=key.request_id,
                    metadata={
                        "request_id": key.request_id,
                        "chunk_hashes": chunk_hashes,
                        "model_name": model_name,
                        "chunk_size": self._ctx.chunk_size,
                        "seq_len": key.num_tokens,
                        "dtypes": [str(d) for d in layout_desc.dtypes],
                        "shapes": [list(s) for s in layout_desc.shapes],
                        "token_ids": unpack_token_ids(key.token_bytes),
                    },
                )
            )

        # Submit one key row per (object group, kv rank), each with its own
        # attention window.
        attn_desc = self._ctx.layout_desc_registry.find_attn_desc(
            model_name, world_size
        )
        session = self._ctx.session_manager.get_or_create(key.request_id)
        session.set_tokens(key.token_bytes)

        start_chunk = min(max(0, key.start // self._ctx.chunk_size), len(chunk_hashes))
        # The engine-covered prefix is never looked up, so it is excluded from
        # the hit-rate denominator and reported separately.
        looked_up_tokens = requested_tokens - start_chunk * self._ctx.chunk_size
        # Evaluate the load policy here (before the lookup identity is
        # recorded) and persist the verdict in the session: an off-mode
        # retrieve re-reads it instead of recomputing the policy from a
        # request that may have changed in the meantime.
        policy_allowed = self._load_policy.should_load(
            KVLoadContext(
                request_id=key.request_id,
                model_name=model_name,
                chunk_size=self._ctx.chunk_size,
                num_lookup_tokens=requested_tokens,
                request_configs=key.request_configs,
            )
        )
        stale_deferred_owners = session.begin_lookup(
            key,
            tuple(attn_desc.num_chunks_in_sw),
            lookup_prefetch_enabled=self._lookup_prefetch,
            policy_allowed=policy_allowed,
        )
        if stale_deferred_owners:
            self._release_stale_deferred_loads(stale_deferred_owners)

        group_layout_descs = self._ctx.layout_desc_registry.find_group_layout_descs(
            model_name, world_size
        )
        if not group_layout_descs:
            logger.error(
                "No group layout descs found for model %s with world size %d "
                "during lookup!",
                model_name,
                world_size,
            )
            self._register_empty_prefetch_job(
                key, early_exit_reason="no_group_layout_descs"
            )
            return

        if not policy_allowed:
            # Report a miss without prefetching: nothing is fetched from L2
            # and no read lock is taken, so the engine has nothing to release.
            # requested_tokens stays non-zero so hit-rate metrics count the
            # declined tokens as unserved.
            self._register_empty_prefetch_job(
                key,
                requested_tokens=looked_up_tokens,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                engine_covered_chunks=start_chunk,
                early_exit_reason="load_policy_recompute",
            )
            return

        # Keep the covered prefix's recency without locking or prefetching
        # it. After the load policy, so a declined lookup leaves no trace.
        if start_chunk:
            self._ctx.storage_manager.touch_cached_keys(
                [
                    obj_key
                    for group_keys in ipc_key_to_object_keys(
                        key,
                        chunk_hashes[:start_chunk],
                        list(range(attn_desc.num_object_groups)),
                    )
                    for obj_key in group_keys
                ]
            )

        # Prefetch only [start, end); status offsets hits back to absolute.
        suffix_hashes = chunk_hashes[start_chunk:]
        if not suffix_hashes:
            # Everything is engine-covered: nothing to lock or prefetch. The
            # empty job still reports the covered prefix as the hit.
            self._register_empty_prefetch_job(
                key,
                requested_tokens=looked_up_tokens,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                start_chunk=start_chunk,
                engine_covered_chunks=start_chunk,
            )
            return

        spec = PrefetchTaskSpec(
            key_groups=ipc_key_to_grouped_object_keys(
                key,
                suffix_hashes,
                list(range(attn_desc.num_object_groups)),
                group_layout_descs,
                attn_desc,
            ),
            num_kv_readers=num_kv_readers,
        )
        if self._lookup_prefetch:
            handle = self._ctx.storage_manager.submit_prefetch_task(
                spec,
                external_request_id=key.request_id,
            )
            query_state = None
        else:
            # Query-only mode: no prefetch task is submitted, so no data
            # moves and no L1 read locks are taken on the request's behalf.
            # The -1 handle mirrors the early-exit jobs: the storage manager
            # is never consulted for this job (the query_state branch below
            # comes first), the handle only satisfies the job record.
            handle = PrefetchHandle(
                prefetch_request_id=-1,
                external_request_id=key.request_id,
                total_requested_keys=0,
                submit_time=time.monotonic(),
            )
            query_state = _LookupQueryState()
        self._register_prefetch_job(
            _PrefetchJob(
                handle=handle,
                row_windows=tuple(row.sliding_window_size for row in spec.key_groups),
                request_id=key.request_id,
                requested_tokens=looked_up_tokens,
                num_object_groups=attn_desc.num_object_groups,
                attn_desc=attn_desc,
                start_chunk=start_chunk,
                engine_covered_chunks=start_chunk,
                prompt_tokens=num_packed_tokens(key.token_bytes),
                engine_hit_tokens=int(
                    (key.request_configs or {}).get(
                        "lmcache.hint.engine_computed_tokens", 0
                    )
                ),
                model_name=model_name,
                cache_salt=key.cache_salt,
                query_state=query_state,
                lookup_prefetch=self._lookup_prefetch,
                locks_held=self._lookup_prefetch,
            )
        )
        if self._query_executor is not None:
            # Exists iff lookup_prefetch is disabled, i.e. exactly for the
            # query jobs registered above.
            self._query_executor.submit(
                self._run_lookup_query, spec, query_state, key.request_id
            )

    @request_handler(HandlerType.BLOCKING)
    def query_prefetch_status(
        self,
        request_id: str,
    ) -> int | None:
        """Poll the status of a prefetch job by request_id.

        Returns the chunk count when the prefetch is complete, or None
        if it is still in progress.  The job entry is automatically
        removed once a non-None result is returned (exactly-once
        semantics).

        Args:
            request_id: The external request ID passed in the lookup key.

        Returns:
            Chunk count (int) when done, None if still in progress,
            0 if the request_id is unknown (already completed and consumed,
            or invalid).
        """
        with self._prefetch_job_lock:
            job = self._prefetch_jobs.get(request_id)
        if job is None:
            logger.warning(
                "Prefetch job for request %s not found (already completed or invalid)",
                request_id,
            )
            return 0

        return self._consume_prefetch_result(job)

    @request_handler(HandlerType.BLOCKING)
    def wait_prefetch_status(
        self,
        request_id: str,
        timeout: float,
    ) -> int | None:
        """Block until a prefetch job completes, then return its chunk count.

        Like query_prefetch_status, but waits for the daemon to publish the
        result instead of returning None while the prefetch is still in
        progress, so the caller does not have to busy-poll. The job entry is
        removed once a non-None result is returned (exactly-once semantics).

        Args:
            request_id: The external request ID passed in the lookup key.
            timeout: Maximum number of seconds to wait for the prefetch.

        Returns:
            Chunk count (int) when done, None if the wait timed out, 0 if the
            request_id is unknown (already completed and consumed, or invalid).
        """
        with self._prefetch_job_lock:
            job = self._prefetch_jobs.get(request_id)
        if job is None:
            logger.warning(
                "Prefetch job for request %s not found (already completed or invalid)",
                request_id,
            )
            return 0

        if job.query_state is not None:
            if not job.query_state.done.wait(timeout):
                return None
        elif not self._ctx.storage_manager.wait_prefetch_status(job.handle, timeout):
            return None
        return self.query_prefetch_status(request_id)

    @request_handler(HandlerType.BLOCKING)
    def free_lookup_locks(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Release read locks acquired during lookup.

        Hashes are computed only for chunks in ``[start, end)`` to avoid
        unnecessary work on tokens outside that range.
        ``start`` and ``end`` must be aligned to ``chunk_size``; it is the
        caller's responsibility to align the boundaries as desired.

        Only the keys the prefetch actually read-locked are released: the
        key's range is floored to the current lookup's ``start``, and each
        extra range resolves against its own boundaries.

        Releases the same per-object count the lookup reserved
        (``key.num_kv_readers``).

        The release is derived from the lookup result recorded on the
        session (hit length, lock model, L1 owners). If that result has not
        been consumed yet it is handed over here first. While the prefetch
        is still running nothing is released: its locks still belong to the
        prefetch controller and expire with the read-lock TTL.

        Args:
            key: Cache key whose read locks should be released.
            tp_size: Legacy wire field; ignored (kept for payload arity).
            extra_ranges: Lock ranges left over from this request's earlier,
                abandoned lookups, as ``(start, end)`` token pairs. Each end
                must be that lookup's hit boundary, so the range resolves to
                exactly the keys it locked (sliding-window groups translate
                from the hit).
        """
        if key.start >= key.end and not extra_ranges:
            return

        session = self._ctx.session_manager.get_or_create(key.request_id)
        if not session.lookup_prefetch_enabled:
            # Query-only mode: the lookup took no L1 read locks and moved
            # no data, so there is nothing to release — not even the
            # abandoned-lookup ranges, which never locked anything either.
            # Reporting ``prefetch_locked_gids`` as empty would instead
            # claim "nothing locked" while the hit set still resolves, so
            # the explicit flag is the source of truth here.
            logger.info(
                "free_lookup_locks for request %s skipped: lookup ran with "
                "lookup_prefetch disabled",
                key.request_id,
            )
            return
        if session.prefetch_hit_chunks < 0:
            # The lookup result has not reached the session yet (no
            # QUERY/WAIT_PREFETCH_STATUS consumed it). Hand it over now so
            # the release below sees the real hit length, lock model and L1
            # owners. While the prefetch is still running its locks belong
            # to the prefetch controller, which settles them itself in
            # _finish_request; releasing them here would double-decrement,
            # so leave them to the controller and the read-lock TTL.
            with self._prefetch_job_lock:
                job = self._prefetch_jobs.get(key.request_id)
            if job is not None and self._consume_prefetch_result(job) is None:
                logger.warning(
                    "free_lookup_locks for request %s while its prefetch is "
                    "still running; leaving its locks to the prefetch controller",
                    key.request_id,
                )
                return

        hit_chunks = session.prefetch_hit_chunks
        if hit_chunks < 0:
            # No lookup result exists (never looked up, or the session was
            # recreated after END_SESSION). L1 locks are anonymous refcounts:
            # guessing a range could strip a concurrent reader's lock.
            logger.warning(
                "free_lookup_locks for request %s without a lookup result; "
                "nothing to release",
                key.request_id,
            )
            return
        # Release exactly the groups the prefetch locked (std lookup: all;
        # CB prefix leg: its prefix set) -- releasing an unlocked group
        # would drop another request's lock on the shared object key.
        lookup_key = session.lookup_ipc_key
        lock_floor = lookup_key.start if lookup_key is not None else 0
        obj_keys: list[ObjectKey] = []
        if key.start < key.end:
            # The lookup never locked below its own ``start``.
            obj_keys.extend(
                resolve_prefetched_obj_keys(
                    self._ctx,
                    replace(key, start=max(key.start, lock_floor)),
                    hit_chunks,
                    session.prefetch_locked_gids,
                )
            )
        for range_start, range_end in extra_ranges:
            if range_start >= range_end:
                continue
            # An abandoned lookup's range ends at its hit boundary, so the
            # range is its own lock model: resolve with that hit, not the
            # current lookup's.
            obj_keys.extend(
                resolve_prefetched_obj_keys(
                    self._ctx,
                    replace(key, start=range_start, end=range_end),
                    range_end // self._ctx.chunk_size,
                    session.prefetch_locked_gids,
                )
            )
        if not obj_keys:
            return

        self._ctx.storage_manager.finish_read_prefetched(
            obj_keys,
            read_locks=key.require_num_kv_readers(),
            l1_owners=self._ctx.get_read_owners(key.request_id),
        )

    @request_handler(HandlerType.BLOCKING)
    def end_session(self, request_id: str) -> None:
        """Remove the session for a finished request.

        Args:
            request_id: The request ID whose session should be removed.
        """
        # Drop the lookup job first so a probe still running for this
        # request stops early (its cancel event reports an all-miss to a
        # state nobody will read) and its query worker returns to the
        # pool.  A late status poll for a popped job resolves to
        # "unknown request", the same answer a double poll gets today.
        with self._prefetch_job_lock:
            job = self._prefetch_jobs.pop(request_id, None)
        if job is not None and job.query_state is not None:
            job.query_state.cancel.set()
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_VLLM_END_SESSION,
                metadata={"request_id": request_id},
            )
        )
        session = self._ctx.session_manager.remove(request_id)
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_REQUEST_END,
                session_id=request_id,
            )
        )
        if session is None:
            logger.warning("Session %s not found, skipping touch", request_id)
            return
        if session.lookup_ipc_key is None:
            logger.warning(
                "Session %s has no lookup ipc key, skipping touch",
                request_id,
            )
            return

        chunk_hashes = [TokenHasher.hash_to_bytes(h) for h in session.get_hashes(0)]
        obj_keys = self._all_object_keys(session.lookup_ipc_key, chunk_hashes)
        # unified touch of all keys, which include retrieved and stored keys
        # TODO(chunxiaozheng): when l2 is enabled, the prefetched keys from l2 are temp
        #  and will be deleted after finish_read_prefetched, when we touch all keys,
        #  these keys has been deleted and will not be touched.
        self._ctx.storage_manager.touch_cached_keys(obj_keys)

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _all_object_keys(
        self,
        key: IPCCacheServerKey,
        chunk_hashes: list[bytes],
    ) -> list[ObjectKey]:
        """Resolve every object key of a request across all object groups.

        The object-group count is read from the layout registry for
        ``key``'s ``(model_name, world_size)``. The order of the returned keys
        is unspecified.

        Args:
            key: The IPC key (model/world/worker, salt).
            chunk_hashes: Chunk hashes to resolve keys for.

        Returns:
            The object keys of all groups and kv ranks for ``chunk_hashes``.
        """
        num_groups = self._ctx.layout_desc_registry.find_attn_desc(
            key.model_name, key.world_size
        ).num_object_groups
        per_group = ipc_key_to_object_keys(key, chunk_hashes, list(range(num_groups)))
        return [obj_key for group_keys in per_group for obj_key in group_keys]

    def _register_prefetch_job(self, job: _PrefetchJob) -> None:
        with self._prefetch_job_lock:
            self._prefetch_jobs[job.request_id] = job

    def _register_empty_prefetch_job(
        self,
        key: IPCCacheServerKey,
        requested_tokens: int = 0,
        num_object_groups: int = 1,
        attn_desc: AttnWindowDesc = DEFAULT_ATTN_WINDOW_DESC,
        start_chunk: int = 0,
        engine_covered_chunks: int = 0,
        early_exit_reason: str = "",
    ) -> None:
        """Register a job that resolves immediately without a prefetch.

        Args:
            key: The lookup's cache key.
            requested_tokens: Hit-rate denominator tokens; 0 on early exits.
            num_object_groups: Object groups of the request's layout.
            attn_desc: The request's attention window descriptor.
            start_chunk: First chunk of the looked-up range; reported as the
                hit when everything below it is engine-covered.
            engine_covered_chunks: Engine-covered chunks below ``key.start``,
                reported as ``apc_covered_tokens``.
            early_exit_reason: The ``lookup()`` branch that returned before
                submitting a prefetch; empty when the lookup simply had
                nothing to fetch.
        """
        self._register_prefetch_job(
            _PrefetchJob(
                handle=PrefetchHandle(
                    prefetch_request_id=-1,
                    external_request_id=key.request_id,
                    total_requested_keys=0,
                    submit_time=time.monotonic(),
                ),
                row_windows=(),
                request_id=key.request_id,
                requested_tokens=requested_tokens,
                num_object_groups=num_object_groups,
                attn_desc=attn_desc,
                start_chunk=start_chunk,
                engine_covered_chunks=engine_covered_chunks,
                prompt_tokens=num_packed_tokens(key.token_bytes),
                engine_hit_tokens=int(
                    (key.request_configs or {}).get(
                        "lmcache.hint.engine_computed_tokens", 0
                    )
                ),
                model_name=key.model_name,
                cache_salt=key.cache_salt,
                early_exit_reason=early_exit_reason,
                lookup_prefetch=False,
                locks_held=False,
            )
        )

    def _consume_prefetch_result(self, job: _PrefetchJob) -> int | None:
        """Hand a finished lookup result over to the request's session.

        Takes the result from the storage manager (each result is returned
        once) or from the query-only probe's state, records the model-wide
        hit length, lock model and retained L1 owners on the session, emits
        ``MP_LOOKUP_PREFETCH_END`` and drops the job. This is the only path
        that moves lookup state into the session, so
        ``query_prefetch_status`` and ``free_lookup_locks`` cannot disagree
        about what a lookup locked.

        Returns:
            The hit chunk count, or None while the prefetch or query is
            still running (the job is kept so a later call can resolve it).
        """
        if job.query_state is not None:
            state = job.query_state
            if not state.done.is_set():
                return None
            result = state.result
            if result is None:
                # Type narrowing only: the query thread assigns its result
                # (all-miss on failure) before signaling ``done``.
                return None
        else:
            result = self._ctx.storage_manager.query_prefetch_status(job.handle)
            if result is None:
                return None
        if job.row_windows:
            found_count, _retain = fold_unfold_grouped(
                result.hit_cells, job.row_windows
            )
            l1_found_count, _l1_retain = fold_unfold_grouped(
                result.l1_hit_cells, job.row_windows
            )
        else:
            # Nothing was submitted (early exit), so nothing can be hit.
            found_count = 0
            l1_found_count = 0

        # The fold covers only the looked-up sub-range: the tier split is
        # attributed on it, so the covered prefix never counts as an L1 hit.
        l1_chunks = min(l1_found_count, found_count)
        l2_chunks = found_count - l1_chunks
        # The engine resolves the hit in absolute chunks; shift it back.
        found_count += job.start_chunk

        # Record the model-wide hit length on the session so a later
        # free_lookup_locks can reconstruct which keys the prefetch
        # read-locked (see ``unfold``: full-attention groups lock the whole
        # hit prefix, sliding-window groups only its in-window suffix).
        session = self._ctx.session_manager.get_or_create(job.request_id)
        session.record_prefetch_result(
            found_count,
            tuple(range(job.attn_desc.num_object_groups)),
            result.l1_owners,
        )

        chunk_size = self._ctx.chunk_size
        covered_tokens = job.engine_covered_chunks * chunk_size
        hit_tokens = (l1_chunks + l2_chunks) * chunk_size
        # Prefix served by either cache: both ranges start at 0 and overlap in
        # the sub-chunk gap below the lookup start, so take the longer, not the sum.
        request_hit_tokens = max(job.engine_hit_tokens, covered_tokens + hit_tokens)
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_LOOKUP_PREFETCH_END,
                session_id=job.request_id,
                metadata={
                    "found_count": found_count,
                    "requested_tokens": job.requested_tokens,
                    # Hit-rate counters cover only the looked-up range; the
                    # engine-covered prefix gets its own field.
                    "apc_covered_tokens": covered_tokens,
                    "hit_tokens": hit_tokens,
                    "l1_hit_tokens": l1_chunks * chunk_size,
                    "l2_hit_tokens": l2_chunks * chunk_size,
                    # Request-level view: the whole prompt as denominator and
                    # what the engine plus LMCache served as numerator.
                    "prompt_tokens": job.prompt_tokens,
                    "engine_hit_tokens": job.engine_hit_tokens,
                    "request_hit_tokens": request_hit_tokens,
                    "l1_hit_keys": result.l1_hit_count,
                    "l2_hit_keys": result.l2_hit_count,
                    # Explicit lock state for this lookup: False means the
                    # reported hit set carries no lookup-time L1 read locks
                    # (query-only mode); the L2->L1 load is deferred to
                    # RETRIEVE.  Early-exit jobs report False for both.
                    "lookup_prefetch": job.lookup_prefetch,
                    "lookup_locks_held": job.locks_held,
                    "early_exit_reason": job.early_exit_reason,
                    "model_name": job.model_name,
                    "cache_salt": job.cache_salt,
                },
            )
        )

        with self._prefetch_job_lock:
            self._prefetch_jobs.pop(job.request_id, None)

        return found_count

    def _run_lookup_query(
        self,
        spec: PrefetchTaskSpec,
        state: _LookupQueryState,
        request_id: str,
    ) -> None:
        """Probe L1/L2 existence for one lookup without moving any data.

        Mirrors the prefetch controller's hit discovery (per-manager L1
        reserve, per-adapter L2 lookup-and-lock) but releases every lock
        before returning: the deferred RETRIEVE load re-acquires exactly the
        range it transfers.  Any failure degrades to an all-miss result so
        the job still resolves and the engine recomputes.

        Runs on the query executor, never on a handler thread.  Each L2
        probe waits at most ``lookup_query_timeout_seconds``, so an
        adapter that never completes costs one deadline instead of a
        permanently stuck worker thread.

        Args:
            spec: The task spec built by ``lookup()``.
            state: The result slot to fill; ``done`` is signaled last.
            request_id: The request, for failure logging.
        """
        num_rows = len(spec.key_groups)
        num_cols = spec.group_size
        try:
            l1_found, l2_found = self._probe_storages(spec, state, request_id)
            result = self._scatter_query_result(l1_found, l2_found, num_rows, num_cols)
        except Exception:
            logger.exception(
                "Query-only lookup for request %s failed; reporting a miss",
                request_id,
            )
            result = _empty_query_result(num_rows, num_cols)
        state.result = result
        state.done.set()

    def _probe_storages(
        self,
        spec: PrefetchTaskSpec,
        state: _LookupQueryState,
        request_id: str,
    ) -> tuple[Bitmap, Bitmap]:
        """Probe L1 managers and L2 adapters for ``spec``'s keys.

        Takes only transient locks: L1 read reservations are finished on
        the same key set in a ``finally``, and each adapter's L2 lookup
        locks are unlocked as soon as its bitmap returns (also in a
        ``finally``, so a probe failure between pinning and unlocking
        cannot leak pins).  A probe that times out or is cancelled is handed
        to the drain thread instead: its task may still complete and pin
        keys, and only its own bitmap names them (see
        ``_drain_lookup_task``).  Memory-tag filters are not applied because
        ``lookup()`` always submits tag-less specs (every manager and active
        adapter participates), exactly as the on-mode submit does today.

        Args:
            spec: The lookup task spec.
            state: The query's state; its cancel event aborts in-flight
                L2 probes (each treated as an all-miss).
            request_id: The request, for logging.

        Returns:
            ``(l1_found, l2_found)`` flat bitmaps indexed in flattened
            row-major key order; ``l2_found`` excludes keys already found
            in L1.
        """
        flattened = [k for row in spec.key_groups for k in row.keys]
        l1_found = Bitmap(len(flattened))
        l2_found = Bitmap(len(flattened))

        for manager in self._ctx.storage_manager.l1_managers():
            locked_keys: list[ObjectKey] = []
            try:
                results = manager.reserve_read(flattened, spec.num_kv_readers)
                for i, key in enumerate(flattened):
                    error, _obj = results[key]
                    if error == L1Error.SUCCESS:
                        locked_keys.append(key)
                        l1_found.set(i)
            finally:
                # Release the probe's reservations immediately: the
                # deferred RETRIEVE load takes its own locks.
                if locked_keys:
                    manager.finish_read(locked_keys, spec.num_kv_readers)

        for _desc, adapter in self._ctx.storage_manager.l2_adapters():
            pinned_keys: list[ObjectKey] = []
            try:
                task_id = adapter.submit_lookup_and_lock_task(
                    flattened, spec.group_layout_descs
                )
                result_bitmap = self._await_lookup_result(adapter, task_id, state)
                if result_bitmap is None:
                    # The adapter may still be running the task and pin the
                    # hits when it completes.  Hand the task id to the drain
                    # thread, which becomes its only poller: a second poller
                    # could miss the single-shot bitmap and leak the pins.
                    self._abandon_lookup_task(adapter, task_id, flattened, request_id)
                else:
                    for i, key in enumerate(flattened):
                        if result_bitmap.test(i):
                            pinned_keys.append(key)
                            if not l1_found.test(i):
                                l2_found.set(i)
            finally:
                # Unlock whatever this probe pinned, even when the bitmap
                # arrived and then something failed before returning: a pin
                # left behind blocks L2 eviction until the adapter closes.
                if pinned_keys:
                    try:
                        adapter.submit_unlock(pinned_keys)
                    except Exception:
                        logger.error(
                            "L2 probe unlock failed for %d pinned keys; "
                            "they stay pinned until the adapter closes",
                            len(pinned_keys),
                        )

        return l1_found, l2_found

    def _await_lookup_result(
        self,
        adapter: L2AdapterInterface,
        task_id: L2TaskId,
        state: _LookupQueryState,
    ) -> Bitmap | None:
        """Wait for one L2 lookup task under the query deadline.

        Args:
            adapter: The adapter the task was submitted to.
            task_id: The submitted task's id.
            state: The query's state; its cancel event aborts the wait.

        Returns:
            The task's result bitmap, or ``None`` when the query deadline
            passed or the lookup was cancelled (both are treated as an
            all-miss for this adapter, and the worker thread returns to
            the pool).  The caller then abandons the task to the drain
            thread, which unlocks whatever the task pins when it completes.
        """
        deadline = time.monotonic() + self._lookup_query_timeout_seconds
        while True:
            if state.cancel.is_set():
                logger.warning(
                    "L2 lookup probe cancelled (task %d); reporting an "
                    "all-miss for this adapter",
                    task_id,
                )
                return None
            result = adapter.query_lookup_and_lock_result(task_id)
            if result is not None:
                return result
            if time.monotonic() >= deadline:
                logger.warning(
                    "L2 lookup probe timed out after %.1fs (task %d); "
                    "reporting an all-miss for this adapter",
                    self._lookup_query_timeout_seconds,
                    task_id,
                )
                return None
            time.sleep(_LOOKUP_QUERY_POLL_SECONDS)

    def _abandon_lookup_task(
        self,
        adapter: L2AdapterInterface,
        task_id: L2TaskId,
        flattened: list[ObjectKey],
        request_id: str,
    ) -> None:
        """Hand an abandoned L2 probe to the drain thread.

        ``query_lookup_and_lock_result`` returns a task's bitmap exactly
        once, so after this call the drain thread is that task's only
        poller and the probe must never query it again.

        Args:
            adapter: The adapter the task was submitted to.
            task_id: The abandoned task's id.
            flattened: The probe's keys, indexed like the task's bitmap.
            request_id: The request, for logging.
        """
        with self._drain_lock:
            if self._drain_thread is None:
                self._drain_thread = threading.Thread(
                    target=self._drain_loop,
                    name="lookup-probe-drain",
                    daemon=True,
                )
                self._drain_thread.start()
        self._drain_queue.put((adapter, task_id, list(flattened), request_id))

    def _drain_loop(self) -> None:
        """Drain abandoned L2 probes until the module closes."""
        while True:
            item = self._drain_queue.get()
            if item is None:
                return
            adapter, task_id, flattened, request_id = item
            self._drain_lookup_task(adapter, task_id, flattened, request_id)

    def _drain_lookup_task(
        self,
        adapter: L2AdapterInterface,
        task_id: L2TaskId,
        flattened: list[ObjectKey],
        request_id: str,
    ) -> None:
        """Unlock the pins of one abandoned L2 probe once it completes.

        The probe already reported its miss, so this only bounds how long
        the drain thread waits: a task that never completes leaves pins
        nothing here can name, and the adapter's own close is the last
        resort.

        Args:
            adapter: The adapter the task was submitted to.
            task_id: The abandoned task's id.
            flattened: The probe's keys, indexed like the task's bitmap.
            request_id: The request, for logging.
        """
        deadline = time.monotonic() + 2 * self._lookup_query_timeout_seconds
        while time.monotonic() < deadline:
            try:
                result = adapter.query_lookup_and_lock_result(task_id)
            except Exception:
                logger.exception(
                    "Polling the abandoned L2 probe (request %s, task %d) "
                    "failed; its pins can no longer be unlocked",
                    request_id,
                    task_id,
                )
                return
            if result is None:
                time.sleep(_LOOKUP_DRAIN_POLL_SECONDS)
                continue
            pinned = [key for i, key in enumerate(flattened) if result.test(i)]
            if pinned:
                try:
                    adapter.submit_unlock(pinned)
                except Exception:
                    logger.exception(
                        "Unlocking the %d pinned keys of an abandoned L2 "
                        "probe (request %s, task %d) failed",
                        len(pinned),
                        request_id,
                        task_id,
                    )
            return
        logger.error(
            "Abandoned L2 probe (request %s, task %d) never completed within "
            "%.1fs; its pins stay until the adapter closes",
            request_id,
            task_id,
            2 * self._lookup_query_timeout_seconds,
        )

    def _release_stale_deferred_loads(
        self, owner_maps: list[dict[ObjectKey, int]]
    ) -> None:
        """Release deferred-load read locks a retried LOOKUP superseded.

        The RETRIEVE that would have claimed these owners will never run:
        the new lookup replaced the identity the claim is keyed on, so
        these locks have no other release path.

        Args:
            owner_maps: Owner maps returned by ``session.begin_lookup``.
        """
        for owners in owner_maps:
            try:
                self._ctx.storage_manager.finish_read_prefetched(
                    list(owners), read_locks=1, l1_owners=owners
                )
            except Exception:
                logger.exception(
                    "Releasing the %d owners of a superseded deferred load "
                    "failed",
                    len(owners),
                )

    def _scatter_query_result(
        self,
        l1_found: Bitmap,
        l2_found: Bitmap,
        num_rows: int,
        num_cols: int,
    ) -> PrefetchResult:
        """Reshape flat probe bitmaps into the per-row result layout.

        Rows are uniform (``num_cols`` keys each), so flat index ``i`` maps
        to row ``i // num_cols``, column ``i % num_cols``.  ``hit_cells``
        is the union of the L1 and L2 finds; ``l1_hit_cells`` and
        ``l2_hit_cells`` stay disjoint, as in the prefetch result contract.

        Args:
            l1_found: Flat bitmap of keys found in an L1 manager.
            l2_found: Flat bitmap of keys found only in L2.
            num_rows: Number of key groups (rows).
            num_cols: Keys per row.

        Returns:
            The per-row ``PrefetchResult`` for the query-only lookup.
        """
        l1_rows = [Bitmap(num_cols) for _ in range(num_rows)]
        l2_rows = [Bitmap(num_cols) for _ in range(num_rows)]
        hit_rows = [Bitmap(num_cols) for _ in range(num_rows)]
        for i in range(len(l1_found)):
            row, col = i // num_cols, i % num_cols
            if l1_found.test(i):
                l1_rows[row].set(col)
                hit_rows[row].set(col)
            elif l2_found.test(i):
                l2_rows[row].set(col)
                hit_rows[row].set(col)
        return PrefetchResult(
            hit_cells=hit_rows,
            l1_hit_cells=l1_rows,
            l2_hit_cells=l2_rows,
        )

    def _active_prefetch_count(self) -> int:
        """Return the number of active prefetch jobs (thread-safe)."""
        with self._prefetch_job_lock:
            return len(self._prefetch_jobs)

    def _setup_metrics(self) -> None:
        """Register OTel observable gauges for lookup module metrics."""
        _gauge = partial(register_gauge, "lmcache.mp_server")
        _gauge(
            "lmcache_mp.active_prefetch_jobs",
            "Number of active prefetch jobs",
            self._active_prefetch_count,
        )
