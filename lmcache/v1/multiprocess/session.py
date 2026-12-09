# SPDX-License-Identifier: Apache-2.0
"""
Session and SessionManager for tracking per-request state
in the multiprocess cache server.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional, overload
import threading
import time

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.periodic_thread import (
    PeriodicThread,
    PeriodicThreadRegistry,
    ThreadLevel,
    ThreadRunSummary,
    create_periodic_thread,
)
from lmcache.v1.common.token_codec import TOKEN_STRIDE, num_packed_tokens
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import ObjectKey

logger = init_logger(__name__)


@dataclass
class RetainedLookupPins:
    """Pins a query-only LOOKUP retains until its RETRIEVE consumes them.

    With ``lookup_prefetch=False`` the lookup reports the L1/L2 hit set it
    probed; retaining the probe's pins (metadata-only, no data movement)
    keeps that hit set valid until the request's RETRIEVE claims it.  L1
    entries map each manager's id to the keys it reserved together with
    their read-lock counts; L2 entries map an adapter's index in
    ``StorageManager.l2_adapters()`` order to the keys its lookup task
    pinned.

    Attributes:
        l1_pins: Manager id -> (object key -> reserved read-lock count).
        l2_pins: Adapter index -> pinned object keys.
    """

    l1_pins: dict[int, dict[ObjectKey, int]] = field(default_factory=dict)
    l2_pins: dict[int, list[ObjectKey]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        """Return whether any pin is held."""
        return bool(self.l1_pins or self.l2_pins)


@dataclass
class Session:
    """Tracks accumulated token IDs and computed chunk hashes for a request.

    Tokens are held in the packed form of
    :mod:`lmcache.v1.common.token_codec`, the layout that arrives on
    the wire and that blake3 hashes; only callers needing ints unpack.

    Thread-safe: all public methods are protected by an internal lock
    to allow concurrent access from multiple TP worker threads.
    """

    request_id: str
    hasher: TokenHasher
    tokens: bytes = b""
    chunk_hashes: list = field(default_factory=list)
    last_prefix_hash: Any = None
    num_chunks_processed: int = 0
    #: Tokens covered by client-computed chunk hashes (see ``update_from_key``);
    #: hashes for them are available without the tokens.
    client_hashed_tokens: int = 0
    created_at: float = field(default_factory=time.time)
    lookup_ipc_key: Optional[IPCCacheServerKey] = None
    prefetch_hit_chunks: int = -1
    prefetch_locked_gids: tuple = ()
    prefetch_group_windows: tuple[int, ...] = ()
    # True (default) when the latest lookup prefetched L2 hits into L1 and
    # therefore holds L1 read locks on the request's behalf; False in
    # query-only mode (``lookup_prefetch=False``), where nothing is pinned
    # at lookup time.  Lock-release paths consult this flag instead of
    # inferring lock ownership from ``prefetch_locked_gids``.
    lookup_prefetch_enabled: bool = True
    # Whether the load policy allowed the current lookup's key set to be
    # loaded at RETRIEVE time.  Persisted at lookup time so that a later
    # RETRIEVE can decide whether a deferred load is authorized without
    # recomputing the policy verdict.
    lookup_policy_allowed: bool = True
    _prefetch_owners: dict[ObjectKey, int] = field(default_factory=dict, repr=False)
    # Per-instance deferred L2 loads (query-only mode): the RETRIEVE key a
    # load served and the L1 read-lock owners it took, keyed by instance id.
    # A failed RETRIEVE claims its instance's entry to release exactly that
    # lock set.
    _deferred_loads: dict[int, tuple[IPCCacheServerKey, dict[ObjectKey, int]]] = field(
        default_factory=dict, repr=False
    )
    # Pins the current query-only lookup retained on behalf of the request
    # (see RetainedLookupPins), released once by the RETRIEVE that claims
    # them, or by the abandon/destroy paths of a request that never
    # retrieves.  ``_lookup_pins_sealed`` keeps a late producer from
    # recording pins after a consumer already claimed (or rejected) them.
    _retained_lookup_pins: Optional[RetainedLookupPins] = field(
        default=None, repr=False
    )
    _lookup_pins_sealed: bool = field(default=False, repr=False)
    extras: dict[str, Any] = field(default_factory=dict)
    _lookup_generation: int = field(default=0, repr=False)
    _failed_retrieve_releases: set[tuple[int, int, int, int, int]] = field(
        default_factory=set, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set_tokens(self, packed_token_ids: bytes) -> None:
        """Update the token sequence (idempotent, replaces not extends).

        Args:
            packed_token_ids: Complete packed token sequence, starting at
                position 0.
        """
        with self._lock:
            self.tokens = packed_token_ids

    def update_from_key(self, key: IPCCacheServerKey) -> None:
        """Take the request's prompt from ``key``: its tokens or its hashes.

        For a key carrying client-computed chunk hashes of ``[0, key.end)``,
        the hashes of chunks not hashed yet are appended, as hashing the
        tokens would have; chunks already hashed keep their hashes, matching
        the token path, where :meth:`set_tokens` never rehashes them.

        Args:
            key: Key carrying ``token_bytes`` or ``chunk_hashes``.

        Raises:
            ValueError: If the key's hashes cannot be used (see
                :meth:`TokenHasher.client_chunk_hashes`).
        """
        if not key.chunk_hashes:
            self.set_tokens(key.token_bytes)
            return
        hashes = self.hasher.client_chunk_hashes(key)
        with self._lock:
            if len(hashes) > self.num_chunks_processed:
                self.chunk_hashes.extend(hashes[self.num_chunks_processed :])
                self.num_chunks_processed = len(hashes)
                self.last_prefix_hash = hashes[-1]
            self.client_hashed_tokens = max(
                self.client_hashed_tokens, len(hashes) * self.hasher.chunk_size
            )

    @overload
    def get_hashes(self, start: int, end: int) -> list: ...

    @overload
    def get_hashes(self, start: int) -> list: ...

    def get_hashes(self, start: int, end: int | None = None) -> list:
        """Compute and return chunk hashes for the [start, end) token range.

        Internally computes rolling hashes up to end_chunk, skipping
        already-computed chunks.

        Two calling conventions are supported (declared via ``@overload``)::

            get_hashes(start, end)  # explicit end
            get_hashes(start)       # end = last full-chunk boundary

        Args:
            start: Start token index (must be aligned to chunk_size).
            end: End token index (must be aligned to chunk_size).
                When omitted (``None``), automatically set to the last
                full-chunk boundary of the current token sequence.

        Returns:
            List of hash values for chunks in [start_chunk, end_chunk).

        Raises:
            ValueError: If an explicit ``end`` exceeds the current tokens
                (hashing past them yields valid-looking garbage).
        """
        chunk_size = self.hasher.chunk_size
        assert start % chunk_size == 0, (
            f"start ({start}) must be a multiple of chunk_size ({chunk_size})"
        )
        start_chunk = start // chunk_size

        with self._lock:
            held = max(num_packed_tokens(self.tokens), self.client_hashed_tokens)
            if end is not None and end > held:
                raise ValueError(
                    f"get_hashes end ({end}) exceeds the session's "
                    f"{held} token(s); the session may have "
                    "been recreated after request cleanup"
                )
            if end is None:
                # No explicit end: use the last full-chunk boundary.
                # Lock must be held here because `self.tokens` may be
                # concurrently replaced by `set_tokens` from another thread.
                end = held - (held % chunk_size)
            assert end % chunk_size == 0, (
                f"end ({end}) must be a multiple of chunk_size ({chunk_size})"
            )
            end_chunk = end // chunk_size
            self._compute_hash(end_chunk)
            return self.chunk_hashes[start_chunk:end_chunk]

    def get_unfull_chunk_hash(self, boundary: int) -> Any:
        """Return the hash of the unfull chunk with boundary ``boundary``.

        A boundary is a token count: the unfull chunk covers the tokens from
        the last chunk boundary at or below it up to it,
        ``[floor(boundary / chunk_size) * chunk_size, boundary)``. It is
        hashed like a full chunk, chaining from the rolling hash of the full
        chunks before it. It has fewer than chunk_size tokens, so its hash
        differs from every full chunk's.

        Args:
            boundary: Token count the unfull chunk reaches; must not be a
                multiple of chunk_size.

        Returns:
            The unfull chunk's hash value.

        Raises:
            ValueError: If ``boundary`` is chunk-aligned or exceeds the current
                tokens.
        """
        chunk_size = self.hasher.chunk_size
        if boundary % chunk_size == 0:
            raise ValueError(
                f"unfull chunk boundary ({boundary}) must not be a multiple of "
                f"chunk_size ({chunk_size})"
            )
        with self._lock:
            num_tokens = num_packed_tokens(self.tokens)
            if boundary > num_tokens:
                raise ValueError(
                    f"unfull chunk boundary ({boundary}) exceeds the session's "
                    f"{num_tokens} token(s)"
                )
            num_full_chunks = boundary // chunk_size
            self._compute_hash(num_full_chunks)
            prefix = (
                self.chunk_hashes[num_full_chunks - 1]
                if num_full_chunks > 0
                else self.hasher.none_hash
            )
            return self.hasher.hash_packed_chunk(
                memoryview(self.tokens)[
                    num_full_chunks * chunk_size * TOKEN_STRIDE : boundary
                    * TOKEN_STRIDE
                ],
                prefix,
            )

    def _compute_hash(self, end_chunk: int) -> None:
        """Compute rolling hashes up to end_chunk.

        Uses cached state to skip already-computed chunks.

        Args:
            end_chunk: Compute hashes up to (but not including) this chunk.
        """
        stride = self.hasher.chunk_size * TOKEN_STRIDE
        # Slicing a memoryview does not copy; slicing the bytes would.
        view = memoryview(self.tokens)

        while self.num_chunks_processed < end_chunk:
            cs = self.num_chunks_processed * stride
            chunk = view[cs : cs + stride]

            prefix = (
                self.last_prefix_hash
                if self.last_prefix_hash is not None
                else self.hasher.none_hash
            )
            h = self.hasher.hash_packed_chunk(chunk, prefix)
            self.last_prefix_hash = h
            self.chunk_hashes.append(h)
            self.num_chunks_processed += 1

    def begin_lookup(
        self,
        key: IPCCacheServerKey,
        group_windows: tuple[int, ...],
        lookup_prefetch_enabled: bool = True,
        policy_allowed: bool = True,
    ) -> list[dict[ObjectKey, int]]:
        """Record a new lookup and reset its per-lookup release state.

        Any pins the previous query-only lookup retained were claimed by
        the caller before this call (``claim_lookup_pins``): this retry
        supersedes them, because the RETRIEVE that would have consumed the
        old hit set never arrives.

        Args:
            key: The lookup key that identifies the request context.
            group_windows: Number of retained sliding-window chunks per
                attention layer group.
            lookup_prefetch_enabled: Whether this lookup prefetches L2 hits
                into L1 (True) or only queries hit locations (False).  When
                False the session holds no lookup-time L1 read locks of the
                prefetch kind, and those release paths skip this lookup's
                results; the probe pins the lookup retained are tracked
                separately via :meth:`record_lookup_pins`.
            policy_allowed: Whether the load policy allows this lookup's
                key set to be loaded at RETRIEVE time.  Persisted so the
                deferred load does not recompute the verdict.

        Returns:
            The deferred-load owner maps the previous lookup still held,
            one per instance still awaiting its RETRIEVE.  A retried LOOKUP
            for the same request supersedes them: the caller releases their
            L1 read locks, because the RETRIEVE that would have claimed
            them will never arrive.
        """
        with self._lock:
            stale_owners = [owners for _key, owners in self._deferred_loads.values()]
            self.lookup_ipc_key = key
            self.prefetch_hit_chunks = -1
            self.prefetch_locked_gids = ()
            self.prefetch_group_windows = group_windows
            self.lookup_prefetch_enabled = lookup_prefetch_enabled
            self.lookup_policy_allowed = policy_allowed
            self._lookup_generation += 1
            self._failed_retrieve_releases.clear()
            self._prefetch_owners.clear()
            self._deferred_loads.clear()
            self._retained_lookup_pins = None
            self._lookup_pins_sealed = False
            return stale_owners

    @property
    def lookup_generation(self) -> int:
        """The generation of the current lookup (increments per LOOKUP)."""
        with self._lock:
            return self._lookup_generation

    def record_lookup_pins(
        self, pins: RetainedLookupPins, lookup_generation: int
    ) -> bool:
        """Record the pins the current query-only lookup retained.

        Args:
            pins: The probe pins to hold until the request's RETRIEVE.
            lookup_generation: The lookup generation the pins belong to,
                from the moment the probe was submitted.

        Returns:
            True when the pins were recorded.  False when they are stale
            (a newer LOOKUP superseded this one, or a consumer already
            claimed the record): the caller must release the pins itself.
        """
        with self._lock:
            if lookup_generation != self._lookup_generation or self._lookup_pins_sealed:
                return False
            self._retained_lookup_pins = pins
            return True

    def claim_lookup_pins(self) -> Optional[RetainedLookupPins]:
        """Claim the current lookup's retained pins, exactly once.

        Claiming seals the record: the first caller gets the pins and every
        later call returns ``None``, which makes the RETRIEVE/abandon
        release paths idempotent without extra bookkeeping.

        Returns:
            The retained pins to release, or ``None`` when none were
            recorded for the current lookup or they were already claimed.
        """
        with self._lock:
            pins = self._retained_lookup_pins
            self._retained_lookup_pins = None
            self._lookup_pins_sealed = True
            return pins

    def record_prefetch_result(
        self,
        hit_chunks: int,
        locked_gids: tuple[int, ...],
        l1_owners: dict[ObjectKey, int] | None = None,
    ) -> None:
        """Record the lock set acquired by the current lookup."""
        with self._lock:
            self.prefetch_hit_chunks = hit_chunks
            self.prefetch_locked_gids = locked_gids
            self._prefetch_owners = dict(l1_owners) if l1_owners is not None else {}

    def get_prefetch_owners(self) -> dict[ObjectKey, int]:
        """Snapshot the L1 owners whose read locks this session's lookup retained."""
        with self._lock:
            return self._prefetch_owners.copy()

    def prepare_failed_retrieve_release(
        self,
        key: IPCCacheServerKey,
    ) -> tuple[int, tuple[int, ...], tuple[int, ...], int] | None:
        """Return a stable snapshot for a failed worker's lock release."""
        if key.worker_id is None:
            return None

        with self._lock:
            if not self.lookup_prefetch_enabled:
                # Query-only lookup: no lookup-time read locks exist, so a
                # failed RETRIEVE has no lock share to release (the deferred
                # load path releases its own locks).
                logger.info(
                    "Skipping failed-retrieve lock release for request %s: "
                    "lookup ran with lookup_prefetch disabled",
                    key.request_id,
                )
                return None
            lookup_key = self.lookup_ipc_key
            hit_chunks = self.prefetch_hit_chunks
            if lookup_key is None or hit_chunks < 0:
                return None

            same_lookup = (
                key.model_name == lookup_key.model_name
                and key.world_size == lookup_key.world_size
                and key.token_bytes == lookup_key.token_bytes
                and key.cache_salt == lookup_key.cache_salt
                and key.start >= lookup_key.start
                and key.end <= lookup_key.end
            )
            if not same_lookup:
                return None

            return (
                hit_chunks,
                self.prefetch_locked_gids,
                self.prefetch_group_windows,
                self._lookup_generation,
            )

    def claim_failed_retrieve_release(
        self,
        instance_id: int,
        key: IPCCacheServerKey,
        lookup_generation: int,
    ) -> bool:
        """Atomically claim one failed worker's prepared lock release.

        A scheduler lookup acquires read locks for every KV worker (or one
        reader count per TP worker for MLA), while RETRIEVE responses are
        per worker instance.  When a worker has lost its GPU registration,
        only that instance's share may be released.  Claiming after key
        resolution makes duplicate failed RETRIEVEs idempotent without
        consuming the claim when resolution itself fails.

        ``False`` is also returned when the session cannot prove ownership of
        the requested range.  In that case it is safer to leave the lock to
        its TTL than to decrement a concurrent request's anonymous L1 count.
        """
        if key.worker_id is None:
            return False

        with self._lock:
            lookup_key = self.lookup_ipc_key
            if lookup_key is None or lookup_generation != self._lookup_generation:
                return False

            same_lookup = (
                key.model_name == lookup_key.model_name
                and key.world_size == lookup_key.world_size
                and key.token_bytes == lookup_key.token_bytes
                and key.cache_salt == lookup_key.cache_salt
                and key.start >= lookup_key.start
                and key.end <= lookup_key.end
            )
            if not same_lookup:
                return False

            owner = (
                lookup_generation,
                instance_id,
                key.worker_id,
                key.start,
                key.end,
            )
            if owner in self._failed_retrieve_releases:
                return False
            self._failed_retrieve_releases.add(owner)
            return True

    def authorize_deferred_load(self, key: IPCCacheServerKey) -> int | None:
        """Authorize a RETRIEVE-time deferred load for ``key``.

        A deferred load may only run when the latest lookup ran in
        query-only mode, the load policy allowed that lookup's key set,
        and the RETRIEVE range falls inside the range that lookup covered.
        The returned lookup generation must be handed back when adopting
        the load's lock owners, so a lookup that superseded this one
        invalidates the load before it locks anything.

        Args:
            key: The RETRIEVE key the deferred load would serve.

        Returns:
            The lookup generation the load is authorized against, or
            ``None`` when no deferred load may run (the caller must treat
            the retrieve as a terminal miss).
        """
        with self._lock:
            if self.lookup_prefetch_enabled:
                return None
            if not self.lookup_policy_allowed:
                return None
            lookup_key = self.lookup_ipc_key
            if lookup_key is None:
                return None
            same_lookup = (
                key.model_name == lookup_key.model_name
                and key.world_size == lookup_key.world_size
                and key.token_bytes == lookup_key.token_bytes
                and key.cache_salt == lookup_key.cache_salt
                and key.start >= lookup_key.start
                and key.end <= lookup_key.end
            )
            if not same_lookup:
                return None
            return self._lookup_generation

    def adopt_deferred_load_owners(
        self,
        instance_id: int,
        key: IPCCacheServerKey,
        owners: dict[ObjectKey, int],
        lookup_generation: int,
    ) -> bool:
        """Record one instance's RETRIEVE-time deferred-load lock ownership.

        Used only in query-only mode (``lookup_prefetch=False``): the
        retrieve's deferred L2 load locks these keys on the instance's
        behalf, and a later failed RETRIEVE releases exactly this set.

        Args:
            instance_id: The worker instance whose RETRIEVE loaded the keys.
            key: The RETRIEVE key the deferred load served.
            owners: The L1 read-lock owners map of the completed load.
            lookup_generation: The generation returned by
                :meth:`authorize_deferred_load` before the load ran.

        Returns:
            True when the ownership was recorded.  False when the lookup
            was superseded (stale generation): the caller must release
            ``owners`` itself and treat the retrieve as a miss.
        """
        with self._lock:
            if lookup_generation != self._lookup_generation:
                return False
            self._prefetch_owners.update(owners)
            self._deferred_loads[instance_id] = (key, dict(owners))
            return True

    def claim_deferred_load_owners(
        self,
        instance_id: int,
        key: IPCCacheServerKey,
    ) -> dict[ObjectKey, int] | None:
        """Claim one instance's deferred-load locks for a failed RETRIEVE.

        Pops the ownership recorded by :meth:`adopt_deferred_load_owners`
        for ``instance_id``, so repeated failure responses are idempotent.

        Args:
            instance_id: The worker instance whose RETRIEVE failed.
            key: The failed RETRIEVE key.

        Returns:
            The owners map to release, or ``None`` when the instance has no
            deferred load on record or it served a different range; those
            locks belong to their own retrieve and are left to it (and to
            the read-lock TTL).
        """
        if key.worker_id is None:
            return None
        with self._lock:
            entry = self._deferred_loads.get(instance_id)
            if entry is None:
                return None
            adopt_key, owners = entry
            if adopt_key.start != key.start or adopt_key.end != key.end:
                # Not this retrieve's locks: leave them to the retrieve
                # that actually adopted them.
                return None
            del self._deferred_loads[instance_id]
            return owners

    def discard_deferred_load_owners(
        self,
        instance_id: int,
        key: IPCCacheServerKey,
    ) -> None:
        """Drop one instance's deferred-load record once its retrieve owns
        the release.

        The retrieve that adopted a deferred load submits a stream-ordered
        read completion that releases exactly those locks.  Removing the
        record here keeps a later failed RETRIEVE for the same instance and
        range from releasing a lock set the completion already owns.

        Args:
            instance_id: The worker instance whose RETRIEVE submitted its
                read completion.
            key: The RETRIEVE key whose completion now owns the release.
        """
        if key.worker_id is None:
            return
        with self._lock:
            entry = self._deferred_loads.get(instance_id)
            if entry is None:
                return
            adopt_key, _ = entry
            if adopt_key.start != key.start or adopt_key.end != key.end:
                return
            del self._deferred_loads[instance_id]


class SessionManager:
    """Thread-safe manager for per-request sessions."""

    DEFAULT_SESSION_TTL = 600  # 10 minutes
    DEFAULT_CLEANUP_INTERVAL = 60.0

    def __init__(
        self,
        hasher: TokenHasher,
        ttl: float = DEFAULT_SESSION_TTL,
        cleanup_interval: float | None = DEFAULT_CLEANUP_INTERVAL,
    ) -> None:
        self._default_hasher = hasher
        self._ttl = ttl
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        #: Callbacks invoked for every destroyed session, so owners of
        #: per-request state (e.g. entries in ``Session.extras``) can release
        #: it however the request ended. See :meth:`_notify_destroyed`.
        self.destroy_listeners: list[Callable[[Session], None]] = []
        self._cleanup_interval = cleanup_interval
        self._cleanup_thread: PeriodicThread | None = None
        if cleanup_interval is not None and cleanup_interval > 0:
            self._cleanup_thread = self._create_cleanup_thread(cleanup_interval)
            self._cleanup_thread.start()

    def get_or_create(
        self, request_id: str, hasher: TokenHasher | None = None
    ) -> Session:
        """Get existing session or create a new one.

        Args:
            request_id: Unique request identifier.
            hasher: Token hasher for a newly created session. Defaults to the
                manager's default hasher.

        Returns:
            The Session for this request_id.
        """
        with self._lock:
            if request_id not in self._sessions:
                self._sessions[request_id] = Session(
                    request_id=request_id, hasher=hasher or self._default_hasher
                )
                logger.debug("Created session for request_id=%s", request_id)
            return self._sessions[request_id]

    def get(self, request_id: str) -> Optional[Session]:
        """Return an existing session without creating ownership state."""
        with self._lock:
            return self._sessions.get(request_id)

    def remove(self, request_id: str) -> Optional[Session]:
        """Remove a session by request_id.

        Args:
            request_id: Unique request identifier.

        Returns:
            The removed session, or None if no session was found.
        """
        with self._lock:
            if request_id not in self._sessions:
                return None
            session = self._sessions[request_id]
            del self._sessions[request_id]
            logger.debug("Removed session for request_id=%s", request_id)
        self._notify_destroyed(session)
        return session

    def cleanup_expired(self) -> int:
        """Remove sessions that have exceeded their TTL.

        Returns:
            Number of sessions removed.
        """
        now = time.time()
        expired: list[Session] = []
        with self._lock:
            for session in self._sessions.values():
                if now - session.created_at > self._ttl:
                    expired.append(session)
            for session in expired:
                del self._sessions[session.request_id]

        for session in expired:
            self._notify_destroyed(session)
        if expired:
            logger.info("Cleaned up %d expired sessions", len(expired))
        return len(expired)

    def _notify_destroyed(self, session: Session) -> None:
        """Run every destroy listener for one removed session.

        Called without the manager lock held: a listener may take other locks
        (e.g. the storage manager's). A listener that raises is logged and
        skipped so destruction always completes.

        Args:
            session: The session that was just removed.
        """
        for listener in list(self.destroy_listeners):
            try:
                listener(session)
            except Exception:
                logger.exception(
                    "Session destroy listener failed for request_id=%s",
                    session.request_id,
                )

    def active_count(self) -> int:
        """Return the number of active sessions.

        Returns:
            Number of currently tracked sessions.
        """
        with self._lock:
            return len(self._sessions)

    def close(self) -> None:
        """Stop the background cleanup thread and unregister it."""
        if self._cleanup_thread is None:
            return

        PeriodicThreadRegistry.get_instance().unregister(self._cleanup_thread.name)
        self._cleanup_thread.stop()
        self._cleanup_thread = None

    def _create_cleanup_thread(self, cleanup_interval: float) -> PeriodicThread:
        def execute_cleanup() -> ThreadRunSummary:
            removed = self.cleanup_expired()
            return ThreadRunSummary(
                success=True,
                message=f"Removed {removed} expired sessions",
                extra_info={"removed_sessions": str(removed)},
            )

        return create_periodic_thread(
            name=f"SessionManager-cleanup-thread-{id(self):x}",
            interval=cleanup_interval,
            execute_fn=execute_cleanup,
            level=ThreadLevel.MEDIUM,
        )
