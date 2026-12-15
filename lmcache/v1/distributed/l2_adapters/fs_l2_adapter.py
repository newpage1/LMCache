# SPDX-License-Identifier: Apache-2.0
"""
File-system based L2 adapter using aiofiles for async I/O.

Stores KV cache objects as raw tensor bytes on disk (no metadata
header).  Each ObjectKey maps to a separate ``.data`` file whose
name encodes all key fields so it can be reversed on startup.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional, Union
import asyncio
import ctypes
import errno
import os
import threading

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.internal_api import (
        L1MemoryDesc,
    )
    from lmcache.v1.memory_management import MemoryObj

# Third Party
import aiofiles
import aiofiles.os

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.base import (
    L2AdapterInterface,
    L2TaskId,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    register_l2_adapter_factory,
)
from lmcache.v1.distributed.l2_adapters.fs_extents import (
    ExtentRead,
    FSExtents,
    Location,
    read_extent,
    session_scope,
)
from lmcache.v1.memory_management import TensorMemoryObj
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)

# errnos with which a filesystem or device refuses O_DIRECT, at open() or
# at the transfer itself. Any of these means "use buffered I/O instead",
# not "this key is lost". (ENOTSUP equals EOPNOTSUPP on Linux.)
_DIRECT_IO_REFUSED_ERRNOS = frozenset({errno.EINVAL, errno.EOPNOTSUPP})


def _device_logical_block_size(path: Path) -> int:
    """Return the logical block size of the block device holding *path*.

    O_DIRECT alignment is set by the device's logical block size, not by
    ``statvfs().f_bsize``, which is the filesystem's preferred I/O size and
    is often larger (4096 on a disk whose logical block size is 512).

    Returns 0 when it cannot be determined, for example on a filesystem
    without a backing block device or on a platform without sysfs.
    """
    try:
        st = os.stat(path)
    except OSError:
        return 0
    dev = Path(f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}")
    # A partition has no queue/ of its own; its parent disk does.
    for queue in (dev / "queue", dev / ".." / "queue"):
        try:
            return int((queue / "logical_block_size").read_text())
        except (OSError, ValueError):
            continue
    return 0


_ExtentSlice = tuple[Location, int, memoryview]
_MAX_EXTENT_SPLITS = 8


def _validate_layer_load(
    num_keys: int, num_buffers: int, layer_index: int, layer_count: int
) -> None:
    if type(layer_index) is not int or layer_index < 0:
        raise ValueError("layer_index must be a non-negative integer")
    if type(layer_count) is not int or layer_count <= 0:
        raise ValueError("layer_count must be a positive integer")
    if num_keys != num_buffers:
        raise ValueError("layer loads require one destination per key")


def _plan_extent_reads(
    locations: list[Location | None],
    objects: list[MemoryObj],
    layer_index: int | None,
    layer_count: int,
    concurrency: int,
) -> tuple[list[list[_ExtentSlice]], list[int]]:
    """Coalesce adjacent ranges, then split long runs at buffer boundaries."""
    candidates: list[_ExtentSlice] = []
    expected_bytes = [0] * len(locations)
    for i, loc in enumerate(locations):
        if loc is None:
            continue
        buf = memoryview(objects[i].byte_array).cast("B")
        if not buf.readonly:
            for part, view in loc.slices(buf, layer_index, layer_count):
                candidates.append((part, i, view))
                expected_bytes[i] += part.size

    candidates.sort(key=lambda entry: (entry[0].path, entry[0].offset))
    runs: list[list[_ExtentSlice]] = []
    start = 0
    while start < len(candidates):
        first = candidates[start][0]
        end = start + 1
        offset = first.end
        while end < len(candidates):
            loc = candidates[end][0]
            if loc.path != first.path or loc.offset != offset:
                break
            offset = loc.end
            end += 1

        parallelism = min(concurrency, _MAX_EXTENT_SPLITS, end - start)
        if parallelism == 1:
            runs.append(candidates[start:end])
        else:
            target = (offset - first.offset + parallelism - 1) // parallelism
            window_start = start
            for index in range(start + 1, end):
                size = candidates[index][0].offset - candidates[window_start][0].offset
                if size >= target:
                    runs.append(candidates[window_start:index])
                    window_start = index
            runs.append(candidates[window_start:end])
        start = end
    return runs, expected_bytes


def _layer_major_shape(
    obj: MemoryObj, byte_size: int
) -> tuple[int, int] | None:
    """Identify the layer and plane counts for a single MP tensor layout."""
    if not isinstance(obj, TensorMemoryObj):
        return None
    shapes, dtypes = obj.metadata.shapes, obj.metadata.dtypes
    if shapes is None or dtypes is None or len(shapes) != 1:
        return None
    shape = shapes[0]
    if len(shape) == 4 and shape[0] in (1, 2):
        planes, layers, slots, hidden = shape
    elif len(shape) == 3:
        layers, slots, hidden = shape
        planes = 1
    else:
        return None
    if (
        min(layers, slots, hidden) <= 0
        or shape.numel() * dtypes[0].itemsize != byte_size
    ):
        return None
    return layers, planes


def _buffer_is_aligned(
    buf: Union[bytearray, memoryview, bytes],
    align: int,
) -> bool:
    """Whether *buf*'s start address is a multiple of *align*.

    O_DIRECT needs the buffer address aligned as well as the offset and
    length. A read-only or empty buffer exposes no address to check, so it
    counts as unaligned and takes the buffered path.
    """
    if align <= 0:
        return False
    try:
        ptr = ctypes.addressof((ctypes.c_byte * 1).from_buffer(buf))
    except (TypeError, ValueError, BufferError):
        return False
    return ptr % align == 0


def _write_full(fd: int, buf: Union[bytearray, memoryview, bytes]) -> None:
    """Loop ``os.write`` until all of *buf* is written.

    A single ``os.write`` may write fewer bytes than asked for. Ignoring
    that would publish a truncated file under the key's final name.
    """
    mv = memoryview(buf).cast("B")
    total = 0
    while total < len(mv):
        n = os.write(fd, mv[total:])
        if n <= 0:
            raise OSError(errno.EIO, "write returned no progress")
        total += n


def _readinto_full(
    f,  # typing: IO[bytes]
    buf: Union[bytearray, memoryview, bytes],
) -> int:
    """Loop readinto() until *buf* is full or EOF.

    A single ``readinto()`` may return fewer bytes than
    *len(buf)* even when more data is available.  This
    helper keeps reading until the buffer is completely
    filled or the file reaches EOF.

    Returns:
        Total number of bytes read.
    """
    mv = memoryview(buf) if not isinstance(buf, memoryview) else buf
    total = 0
    while total < len(mv):
        n = f.readinto(mv[total:])
        if n is None or n == 0:
            break
        total += n
    return total


async def _async_readinto_full(
    f,  # aiofiles async file handle
    buf: Union[bytearray, memoryview, bytes],
) -> int:
    """Async version of :func:`_readinto_full`."""
    mv = memoryview(buf) if not isinstance(buf, memoryview) else buf
    total = 0
    while total < len(mv):
        n = await f.readinto(mv[total:])
        if n is None or n == 0:
            break
        total += n
    return total


class FSL2AdapterConfig(L2AdapterConfigBase):
    """
    Config for the filesystem-backed L2 adapter.

    Fields:
    - base_path: directory for storing KV cache files.
    - relative_tmp_dir: optional relative sub-dir for
      temp files (same as fs_connector_relative_tmp_dir).
    """

    def __init__(
        self,
        base_path: str,
        relative_tmp_dir: Optional[str] = None,
        read_ahead_size: Optional[int] = None,
        use_odirect: bool = False,
        flatcake_enabled: bool = False,
        flatcake_read_concurrency: int = 1,
        flatcake_extent_bytes: int = 0,
        flatcake_session_extents: bool = False,
        flatcake_preallocate: bool = False,
        flatcake_layer_major: bool = False,
    ):
        """Initialize FSL2AdapterConfig.

        Args:
            base_path: Directory for storing KV cache files.
            relative_tmp_dir: Relative sub-dir under
                base_path for temp files during writes.
            read_ahead_size: If set, trigger filesystem
                readahead by issuing a small initial read
                of this many bytes before reading the rest.
            use_odirect: If True, bypass the OS page cache
                using O_DIRECT for both reads and writes.
                Requires buffer sizes aligned to the
                filesystem block size.
            flatcake_enabled: Enable bounded concurrent reads for batches.
            flatcake_read_concurrency: Maximum concurrent reads when the
                FlatCake path is enabled.
            flatcake_extent_bytes: Extent size for append-only files. Zero
                keeps the one-file-per-object format.
            flatcake_session_extents: Group extent appends by the optional
                ``lmcache.session_id`` request attribute.
            flatcake_preallocate: Reserve the byte limit of each new session
                extent on filesystems that support preallocation.
            flatcake_layer_major: Write supported KV batches in layer order.
        """
        self.base_path = base_path
        self.relative_tmp_dir = relative_tmp_dir
        self.read_ahead_size = read_ahead_size
        self.use_odirect = use_odirect
        self.flatcake_enabled = flatcake_enabled
        self.flatcake_read_concurrency = flatcake_read_concurrency
        self.flatcake_extent_bytes = flatcake_extent_bytes
        self.flatcake_session_extents = flatcake_session_extents
        self.flatcake_preallocate = flatcake_preallocate
        self.flatcake_layer_major = flatcake_layer_major

    @classmethod
    def from_dict(cls, d: dict) -> "FSL2AdapterConfig":
        base_path = d.get("base_path")
        if not isinstance(base_path, str) or not base_path:
            raise ValueError("base_path must be a non-empty string")
        relative_tmp_dir = d.get("relative_tmp_dir", None)
        if relative_tmp_dir is not None:
            if not isinstance(relative_tmp_dir, str):
                raise ValueError("relative_tmp_dir must be a string")
        read_ahead_size = d.get("read_ahead_size", None)
        if read_ahead_size is not None:
            if not isinstance(read_ahead_size, int) or read_ahead_size <= 0:
                raise ValueError("read_ahead_size must be a positive integer")
        use_odirect = d.get("use_odirect", False)
        if not isinstance(use_odirect, bool):
            raise ValueError("use_odirect must be a boolean")
        flatcake_enabled = d.get("flatcake_enabled", False)
        if not isinstance(flatcake_enabled, bool):
            raise ValueError("flatcake_enabled must be a boolean")
        flatcake_read_concurrency = d.get("flatcake_read_concurrency", 1)
        if (
            isinstance(flatcake_read_concurrency, bool)
            or not isinstance(flatcake_read_concurrency, int)
            or flatcake_read_concurrency <= 0
        ):
            raise ValueError("flatcake_read_concurrency must be a positive integer")
        flatcake_extent_bytes = d.get("flatcake_extent_bytes", 0)
        if (
            isinstance(flatcake_extent_bytes, bool)
            or not isinstance(flatcake_extent_bytes, int)
            or flatcake_extent_bytes < 0
        ):
            raise ValueError("flatcake_extent_bytes must be a non-negative integer")
        flatcake_session_extents = d.get("flatcake_session_extents", False)
        if not isinstance(flatcake_session_extents, bool):
            raise ValueError("flatcake_session_extents must be a boolean")
        flatcake_preallocate = d.get("flatcake_preallocate", False)
        if not isinstance(flatcake_preallocate, bool):
            raise ValueError("flatcake_preallocate must be a boolean")
        if flatcake_preallocate and not (
            flatcake_session_extents and flatcake_extent_bytes
        ):
            raise ValueError("flatcake_preallocate requires session extents")
        flatcake_layer_major = d.get("flatcake_layer_major", False)
        if not isinstance(flatcake_layer_major, bool):
            raise ValueError("flatcake_layer_major must be a boolean")
        if flatcake_layer_major and not flatcake_extent_bytes:
            raise ValueError("flatcake_layer_major requires extent mode")
        return cls(
            base_path=base_path,
            relative_tmp_dir=relative_tmp_dir,
            read_ahead_size=read_ahead_size,
            use_odirect=use_odirect,
            flatcake_enabled=flatcake_enabled,
            flatcake_read_concurrency=flatcake_read_concurrency,
            flatcake_extent_bytes=flatcake_extent_bytes,
            flatcake_session_extents=flatcake_session_extents,
            flatcake_preallocate=flatcake_preallocate,
            flatcake_layer_major=flatcake_layer_major,
        )

    @classmethod
    def help(cls) -> str:
        return (
            "FS L2 adapter config fields:\n"
            "- base_path (str): directory for KV cache "
            "files (required)\n"
            "- relative_tmp_dir (str): relative sub-dir "
            "for temp files (optional, same as "
            "fs_connector_relative_tmp_dir)\n"
            "- read_ahead_size (int): trigger fs "
            "readahead by reading this many bytes first "
            "(optional)\n"
            "- use_odirect (bool): bypass page cache "
            "via O_DIRECT (optional, default false)\n"
            "- flatcake_enabled (bool): enable bounded concurrent reads "
            "for each load batch (default false)\n"
            "- flatcake_read_concurrency (int): maximum concurrent reads "
            "when flatcake_enabled is true (default 1)\n"
            "- flatcake_extent_bytes (int): append-only extent size in bytes "
            "(default 0, disabled)\n"
            "- flatcake_session_extents (bool): group appends by session id "
            "(default false)\n"
            "- flatcake_preallocate (bool): preallocate session extent files "
            "(default false)\n"
            "- flatcake_layer_major (bool): write layers contiguously within "
            "a batch in extent mode "
            "(default false)"
        )


class FSL2Adapter(L2AdapterInterface):
    """
    File-system backed L2 adapter with async I/O via *aiofiles*.

    Each file stores **only** the raw tensor bytes (no metadata
    header), which gives maximum I/O throughput.  The file name
    itself encodes the full ``ObjectKey`` so it is reversible.

    Thread safety is ensured via a lock for shared bookkeeping
    and an asyncio event loop running on a dedicated daemon
    thread.
    """

    _DELETE_CONCURRENCY = 64

    # One executor job stores up to this many keys or bytes, whichever comes
    # first, so a batch cannot monopolise a worker while large objects are
    # written and small-object batches still amortise the handoff.
    _STORE_JOB_MAX_KEYS = 32
    _STORE_JOB_MAX_BYTES = 8 * 1024 * 1024

    def __init__(self, config: FSL2AdapterConfig):
        super().__init__()
        self._config = config
        base = config.base_path
        self._base_path = Path(base)
        self._base_path.mkdir(parents=True, exist_ok=True)

        # Temp-file strategy aligned with FSConnector:
        # if relative_tmp_dir is set, write to a sub-dir;
        # otherwise fall back to a .tmp suffix.
        self._relative_tmp_dir: Optional[Path] = None
        if config.relative_tmp_dir is not None:
            self._relative_tmp_dir = Path(config.relative_tmp_dir)
            if (
                self._relative_tmp_dir.is_absolute()
                or ".." in self._relative_tmp_dir.parts
            ):
                raise ValueError("Invalid relative_tmp_dir: " + config.relative_tmp_dir)
            (self._base_path / self._relative_tmp_dir).mkdir(
                parents=False, exist_ok=True
            )

        # I/O tuning options aligned with FSConnector
        self._read_ahead_size = config.read_ahead_size
        self._use_odirect = config.use_odirect
        self._read_slots = (
            asyncio.Semaphore(config.flatcake_read_concurrency)
            if config.flatcake_enabled and config.flatcake_read_concurrency > 1
            else None
        )
        self._os_disk_bs = 0
        # O_DIRECT fallbacks repeat for every object of a misaligned or
        # refusing deployment, so each kind is logged once per adapter.
        self._warned_unaligned = False
        self._warned_refused = False
        if self._use_odirect:
            self._os_disk_bs = (
                _device_logical_block_size(self._base_path)
                or os.statvfs(self._base_path).f_bsize
            )

        self._extents = None
        if config.flatcake_extent_bytes:
            if config.shared:
                raise ValueError("flatcake_extent_bytes requires a private fs adapter")
            self._extents = FSExtents(self._base_path / "extents")
            recovered = self._extents.entries()
            self._record_stored_bytes(
                [key for key, _ in recovered], [size for _, size in recovered]
            )

        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()

        # Task bookkeeping
        self._next_task_id: L2TaskId = 0
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}
        self._completed_lookup_tasks: dict[L2TaskId, Bitmap] = {}
        self._completed_load_tasks: dict[L2TaskId, Bitmap] = {}
        self._lock = threading.Lock()
        self._read_runs = 0
        self._read_bytes = 0
        self._direct_read_runs = 0
        self._buffered_read_runs = 0
        self._direct_read_bytes = 0
        self._buffered_read_bytes = 0

        # Background asyncio event loop
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._run_event_loop, daemon=True)
        self._loop_thread.start()

        logger.info(
            "Initialized FSL2Adapter with base_path=%s, "
            "relative_tmp_dir=%s, "
            "read_ahead_size=%s, use_odirect=%s",
            self._base_path,
            self._relative_tmp_dir,
            self._read_ahead_size,
            self._use_odirect,
        )

    # ------------------------------------------------------------------
    # Event Fd Interface
    # ------------------------------------------------------------------

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    # ------------------------------------------------------------------
    # Store Interface
    # ------------------------------------------------------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._get_next_task_id()

        asyncio.run_coroutine_threadsafe(
            self._execute_store(keys, objects, task_id),
            self._loop,
        )
        return task_id

    def pop_completed_store_tasks(
        self,
    ) -> dict[L2TaskId, L2StoreResult]:
        """Pop all completed store tasks.

        Returns:
            dict[L2TaskId, L2StoreResult]: a dictionary mapping the task
            id to an ``L2StoreResult`` that encodes both the success flag
            and the bytes actually transferred.
        """
        with self._lock:
            completed = self._completed_store_tasks
            self._completed_store_tasks = {}
        return completed

    # ------------------------------------------------------------------
    # Lookup and Lock Interface
    # ------------------------------------------------------------------

    def supports_partial_lookup(self) -> bool:
        """Private FS lookup accepts arbitrary key subsets."""
        return not self._config.shared

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        with self._lock:
            task_id = self._get_next_task_id()

        asyncio.run_coroutine_threadsafe(
            self._execute_lookup(keys, task_id),
            self._loop,
        )
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._completed_lookup_tasks.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        # No-op: the FS adapter tracks no per-key locks — a delete
        # racing the lookup→load window degrades the load to a miss.
        pass

    # ------------------------------------------------------------------
    # Load Interface
    # ------------------------------------------------------------------

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._get_next_task_id()

        asyncio.run_coroutine_threadsafe(
            self._execute_load(keys, objects, task_id),
            self._loop,
        )
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._completed_load_tasks.pop(task_id, None)

    def submit_load_layer_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        layer_index: int,
        *,
        layer_count: int = 1,
    ) -> L2TaskId:
        """Read a contiguous layer range into plane-major buffers in key order.

        The caller owns each writable buffer until the result is consumed
        through query_load_result. Missing, incompatible, and short entries
        leave the corresponding bit clear. A miss may have modified the
        buffer, so only completed entries may be used. Each completed entry
        contains all requested layers of the first plane, then all layers of
        the second plane for two-plane KV.

        Args:
            keys: Objects to read.
            objects: Writable compact destinations, one per key.
            layer_index: Zero-based first layer in the range.
            layer_count: Positive number of consecutive layers to read.

        Returns:
            Task ID for :meth:`query_load_result`.

        Raises:
            ValueError: An invalid layer index, count, or number of buffers.
        """
        _validate_layer_load(len(keys), len(objects), layer_index, layer_count)
        with self._lock:
            task_id = self._get_next_task_id()
        asyncio.run_coroutine_threadsafe(
            self._execute_load(
                keys, objects, task_id, layer_index=layer_index, layer_count=layer_count
            ),
            self._loop,
        )
        return task_id

    @contextmanager
    def open_layer_reader(
        self,
        keys: list[ObjectKey],
        *,
        expected_geometry: tuple[int, int, int] | None = None,
    ) -> Iterator[Callable[[list[MemoryObj], int, int], Bitmap]]:
        """Pin one layer-major snapshot across a sequence of layer reads.

        Args:
            keys: Objects to read, in destination order.
            expected_geometry: Optional ``(layers, planes, object_bytes)``
                required for every key when supplied. Validation happens
                before the reader yields, so callers never begin a partial
                layer transfer.

        Yields:
            A synchronous reader accepting destinations, first layer, and layer
            count. Missing, incompatible, and short reads leave their bits clear.
            Each call drains its I/O before returning. Call from one thread
            outside the adapter event loop and keep the adapter open.

        Raises:
            RuntimeError: Extent mode is disabled or the reader has closed.
            OSError: A backing file could not be opened.
            ValueError: The snapshot is incomplete or incompatible with
                the supplied geometry.
        """
        if self._extents is None:
            raise RuntimeError("Layer readers require extent mode")
        with self._extents.open_layer_snapshot(
            keys,
            use_odirect=self._use_odirect,
            expected_geometry=expected_geometry,
            path_recorder=self._record_extent_path,
        ) as (locations, read):
            read_run = partial(self._read_extent_run, read=read)
            closed = False

            def read_layers(
                objects: list[MemoryObj], layer_index: int, layer_count: int
            ) -> Bitmap:
                if closed:
                    raise RuntimeError("Layer reader is closed")
                _validate_layer_load(
                    len(locations), len(objects), layer_index, layer_count
                )
                future = asyncio.run_coroutine_threadsafe(
                    self._load_extents(
                        locations, objects, layer_index, layer_count, read_run=read_run
                    ),
                    self._loop,
                )
                loaded, runs, size = future.result()
                bitmap = Bitmap(len(locations))
                for index in loaded:
                    bitmap.set(index)
                with self._lock:
                    self._read_runs += runs
                    self._read_bytes += size
                return bitmap

            try:
                yield read_layers
            finally:
                closed = True

    # ------------------------------------------------------------------
    # Status Interface
    # ------------------------------------------------------------------

    def report_status(self) -> dict:
        """Return a status dict for the FS L2 adapter."""
        extent_keys, extent_files = self._extents.stats() if self._extents else (0, 0)
        with self._lock:
            read_runs, read_bytes = self._read_runs, self._read_bytes
            direct_runs, direct_bytes = self._direct_read_runs, self._direct_read_bytes
            buffered_runs = self._buffered_read_runs
            buffered_bytes = self._buffered_read_bytes
        return {
            "is_healthy": self._loop_thread.is_alive(),
            "type": "FSL2Adapter",
            "base_path": str(self._base_path),
            "use_odirect": self._use_odirect,
            "flatcake_enabled": self._config.flatcake_enabled,
            "flatcake_read_concurrency": self._config.flatcake_read_concurrency,
            "flatcake_extent_bytes": self._config.flatcake_extent_bytes,
            "flatcake_session_extents": self._config.flatcake_session_extents,
            "flatcake_preallocate": self._config.flatcake_preallocate,
            "flatcake_layer_major": self._config.flatcake_layer_major,
            "extent_keys": extent_keys,
            "extent_files": extent_files,
            "read_runs": read_runs,
            "read_bytes": read_bytes,
            "extent_direct_read_runs": direct_runs,
            "extent_buffered_read_runs": buffered_runs,
            "extent_direct_read_bytes": direct_bytes,
            "extent_buffered_read_bytes": buffered_bytes,
            "direct_read_runs": direct_runs,
            "buffered_read_runs": buffered_runs,
            "direct_read_bytes": direct_bytes,
            "buffered_read_bytes": buffered_bytes,
            "event_loop_alive": self._loop_thread.is_alive(),
        }

    # ------------------------------------------------------------------
    # Eviction Interface
    # ------------------------------------------------------------------

    def delete(self, keys: list[ObjectKey]) -> None:
        """Delete each key's backing file and notify listeners.

        Args:
            keys: The object keys to delete.

        Note:
            No per-key locks: a delete racing a load turns that load
            into a miss; racing a store of the same key may leave the
            key re-stored.
        """
        if not keys:
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(
                self._execute_delete(keys),
                self._loop,
            )
            deleted_keys, deleted_sizes = fut.result(timeout=30.0)
        except Exception as e:
            logger.warning("FSL2Adapter delete failed: %s", e)
            return
        if deleted_keys:
            self._notify_keys_deleted(deleted_keys, deleted_sizes)

    # ``get_usage()`` is inherited from ``L2AdapterInterface``. The base
    # class maintains byte totals via ``_notify_keys_stored`` /
    # ``_notify_keys_deleted``, but the FS adapter declares no max capacity
    # (default 0) so ``supports_global_eviction`` returns ``False`` and
    # ``usage_fraction == -1.0`` — the eviction controller treats this as
    # "no eviction signal" and skips the adapter entirely.

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def get_memory_tags(self) -> MemoryTags:
        """Return local storage tags; remote when the adapter is shared."""
        residency = (
            MemoryResidency.REMOTE if self._config.shared else MemoryResidency.LOCAL
        )
        return MemoryTags(MemorySegment.STORAGE, residency)

    def close(self) -> None:
        async def _stop_tasks():
            tasks = [
                t
                for t in asyncio.all_tasks(self._loop)
                if t is not asyncio.current_task()
            ]
            if self._extents is None:
                for task in tasks:
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if self._extents is not None:
                await self._loop.shutdown_default_executor()

        if self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(_stop_tasks(), self._loop)
            try:
                fut.result(timeout=None if self._extents is not None else 5)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)

        self._loop_thread.join()
        self._loop.close()
        if self._extents is not None:
            self._extents.close()

        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()
        logger.info("FSL2Adapter closed")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _get_next_task_id(self) -> L2TaskId:
        tid = self._next_task_id
        self._next_task_id += 1
        return tid

    def _key_to_path(self, key: ObjectKey) -> Path:
        return self._base_path / encode_fs_filename(key)

    async def _key_exists_on_disk(
        self,
        key: ObjectKey,
    ) -> bool:
        """Check whether the file for *key* exists on disk.

        Uses ``aiofiles.os.path.exists`` so the check is
        non-blocking and always reflects the real FS state,
        which is critical for multi-node shared-FS setups.
        """
        path = self._key_to_path(key)
        return await aiofiles.os.path.exists(path)

    def _key_to_file_and_tmp_path(self, key: ObjectKey) -> tuple[Path, Path]:
        """Return ``(final_path, tmp_path)``.

        When ``relative_tmp_dir`` is configured, the temp file
        is placed under that sub-directory (same behaviour as
        ``FSConnector._get_file_and_tmp_path``).  Otherwise a
        ``.tmp`` suffix is used.
        """
        fname = encode_fs_filename(key)
        final = self._base_path / fname
        if self._relative_tmp_dir is not None:
            tmp = self._base_path / self._relative_tmp_dir / fname
        else:
            tmp = final.with_suffix(".tmp")
        return final, tmp

    # ---- O_DIRECT helpers -----------------------------------------------

    def _odirect_usable(
        self, file_path: Path, buf: Union[bytearray, memoryview, bytes]
    ) -> bool:
        """Whether *buf* meets O_DIRECT's length and address alignment."""
        bs = self._os_disk_bs
        if bs > 0 and len(buf) % bs == 0 and _buffer_is_aligned(buf, bs):
            return True
        if not self._warned_unaligned:
            self._warned_unaligned = True
            logger.warning(
                "Cannot use O_DIRECT for %s: buffer of %d bytes is not aligned "
                "to block size %d, using buffered I/O. Further unaligned "
                "buffers will not be logged.",
                file_path.name,
                len(buf),
                bs,
            )
        return False

    def _warn_refused(self, op: str, file_path: Path, e: OSError) -> None:
        if self._warned_refused:
            return
        self._warned_refused = True
        logger.warning(
            "O_DIRECT %s of %s refused (%s), using buffered I/O. Further "
            "refusals will not be logged.",
            op,
            file_path.name,
            errno.errorcode.get(e.errno or 0, e.errno),
        )

    def _read_with_odirect(
        self,
        file_path: Path,
        dst_buf: Union[bytearray, memoryview, bytes],
    ) -> int:
        """Synchronous O_DIRECT read into *dst_buf*.

        Falls back to a buffered read when *dst_buf* is not aligned, or when
        the filesystem refuses O_DIRECT. Any other error, including a missing
        file, propagates to the caller, so a failed read is not mistaken for
        a short one.

        Returns the number of bytes actually read.
        Runs in an executor (not on the event loop).
        """
        if self._odirect_usable(file_path, dst_buf):
            try:
                fd = os.open(
                    str(file_path),
                    os.O_RDONLY | getattr(os, "O_DIRECT", 0),
                )
                try:
                    fdo = os.fdopen(fd, "rb", buffering=0)
                except BaseException:
                    os.close(fd)
                    raise
                with fdo:
                    return _readinto_full(fdo, dst_buf)
            except OSError as e:
                if e.errno not in _DIRECT_IO_REFUSED_ERRNOS:
                    raise
                self._warn_refused("read", file_path, e)
        with open(file_path, "rb") as f:
            return _readinto_full(f, dst_buf)

    def _write_with_odirect(
        self, file_path: Path, buf: Union[bytearray, memoryview, bytes]
    ) -> None:
        """Synchronous O_DIRECT write of *buf*.

        Falls back to a buffered write when *buf* is not aligned, or when
        the filesystem refuses O_DIRECT. The buffered write starts over, so a
        partial O_DIRECT write never survives. Any other error propagates.

        Runs in an executor (not on the event loop).
        """
        if self._odirect_usable(file_path, buf):
            try:
                fd = os.open(
                    str(file_path),
                    os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, "O_DIRECT", 0),
                    0o644,
                )
                try:
                    _write_full(fd, buf)
                finally:
                    os.close(fd)
                return
            except OSError as e:
                if e.errno not in _DIRECT_IO_REFUSED_ERRNOS:
                    raise
                self._warn_refused("write", file_path, e)
        with open(file_path, "wb") as f:
            f.write(buf)

    # ---- store ----------------------------------------------------------

    def _store_keys_sync(
        self,
        pairs: list[tuple[ObjectKey, "MemoryObj"]],
    ) -> tuple[list[ObjectKey], list[int], bool]:
        """Store a bounded batch in one executor job.

        Runs on the executor thread: one open/write/replace per key, with the
        same skip-existing and failure-isolation rules as the per-key path.
        The file-exists check runs before ``byte_array`` is touched, so a key
        that is already on disk never depends on the source object.

        Returns the stored keys, their sizes, and whether any key failed.
        """
        stored: list[ObjectKey] = []
        sizes: list[int] = []
        failed = False
        for key, obj in pairs:
            file_path, tmp_path = self._key_to_file_and_tmp_path(key)
            if os.path.exists(file_path):
                continue
            try:
                buf = obj.byte_array
                size = len(buf)
                if self._use_odirect:
                    self._write_with_odirect(tmp_path, buf)
                else:
                    fd = os.open(
                        tmp_path,
                        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                        0o644,
                    )
                    try:
                        _write_full(fd, buf)
                    finally:
                        os.close(fd)
                os.replace(tmp_path, file_path)
            except Exception:
                logger.exception("FSL2Adapter failed to store %s", file_path)
                try:
                    os.unlink(tmp_path)
                except OSError:
                    # Best-effort cleanup: the temp path may not exist, or a
                    # pre-existing directory may occupy it. Never let cleanup
                    # abort the rest of the batch.
                    pass
                failed = True
                continue
            stored.append(key)
            sizes.append(size)
            logger.debug("FSL2Adapter stored key %s (%d bytes)", file_path.name, size)
        return stored, sizes, failed

    def _store_extent_sync(
        self, pairs: list[tuple[ObjectKey, MemoryObj]]
    ) -> tuple[list[ObjectKey], list[int], bool]:
        assert self._extents is not None
        pending = [
            (key, obj, memoryview(obj.byte_array).cast("B"))
            for (key, obj), loc in zip(
                pairs, self._extents.locations(key for key, _ in pairs), strict=True
            )
            if loc is None and not self._key_to_path(key).exists()
        ]
        if not pending:
            return [], [], False
        direct = self._use_odirect and all(
            self._odirect_usable(self._base_path, buf) for _, _, buf in pending
        )
        groups: dict[str | None, list[tuple[ObjectKey, MemoryObj, memoryview]]] = {}
        for key, obj, buf in pending:
            scope = (
                session_scope(key) if self._config.flatcake_session_extents else None
            )
            groups.setdefault(scope, []).append((key, obj, buf))
        stored: list[tuple[ObjectKey, int]] = []
        failed = False
        for scope, group in groups.items():
            layer_major = None
            if self._config.flatcake_layer_major:
                layouts = {
                    (_layer_major_shape(obj, len(buf)), len(buf))
                    for _, obj, buf in group
                }
                if len(layouts) == 1:
                    layer_major, _ = layouts.pop()
            try:
                stored.extend(
                    self._extents.store(
                        [(key, buf) for key, _, buf in group],
                        direct=direct,
                        scope=scope,
                        max_bytes=self._config.flatcake_extent_bytes,
                        alignment=self._os_disk_bs or 1,
                        preallocate=self._config.flatcake_preallocate,
                        layer_major=layer_major,
                    )
                )
            except OSError:
                logger.exception("FSL2Adapter failed to write an extent")
                failed = True
        return [key for key, _ in stored], [size for _, size in stored], failed

    def _store_batches(
        self,
        keys: list[ObjectKey],
        objects: list["MemoryObj"],
    ) -> Iterator[list[tuple[ObjectKey, "MemoryObj"]]]:
        """Yield bounded batches, checking the byte limit before each add."""
        batch: list[tuple[ObjectKey, "MemoryObj"]] = []
        batch_bytes = 0
        max_bytes = self._config.flatcake_extent_bytes or self._STORE_JOB_MAX_BYTES
        for key, obj in zip(keys, objects, strict=True):
            size = obj.get_size()
            if batch and (
                len(batch) >= self._STORE_JOB_MAX_KEYS
                or batch_bytes + size > max_bytes
            ):
                yield batch
                batch = []
                batch_bytes = 0
            batch.append((key, obj))
            batch_bytes += size
        if batch:
            yield batch

    async def _execute_store(
        self,
        keys: list[ObjectKey],
        objects: list["MemoryObj"],
        task_id: L2TaskId,
    ) -> None:
        success = True
        bytes_written = 0
        stored_keys: list[ObjectKey] = []
        stored_sizes: list[int] = []
        store = self._store_extent_sync if self._extents else self._store_keys_sync

        try:
            for batch in self._store_batches(keys, objects):
                try:
                    stored, sizes, failed = await self._loop.run_in_executor(
                        None, store, batch
                    )
                except Exception:
                    logger.exception("FSL2Adapter store task %s failed", task_id)
                    success = False
                    continue
                stored_keys.extend(stored)
                stored_sizes.extend(sizes)
                bytes_written += sum(sizes)
                success = success and not failed
        except Exception:
            logger.exception("FSL2Adapter store task %s failed", task_id)
            success = False

        if stored_keys:
            self._notify_keys_stored(stored_keys, stored_sizes)

        with self._lock:
            self._completed_store_tasks[task_id] = L2StoreResult(success, bytes_written)
        self._store_efd.notify()

    # ---- lookup ---------------------------------------------------------

    async def _execute_lookup(
        self,
        keys: list[ObjectKey],
        task_id: L2TaskId,
    ) -> None:
        bitmap = Bitmap(len(keys))
        locations = (
            self._extents.locations(keys) if self._extents else [None] * len(keys)
        )
        for i, key in enumerate(keys):
            if locations[i] is not None or await self._key_exists_on_disk(key):
                bitmap.set(i)

        with self._lock:
            self._completed_lookup_tasks[task_id] = bitmap
        self._lookup_efd.notify()

    # ---- load -----------------------------------------------------------

    async def _execute_load(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
        *,
        layer_index: int | None = None,
        layer_count: int = 1,
    ) -> None:
        bitmap = Bitmap(len(keys))
        read_slots = self._read_slots
        read_runs = 0
        read_bytes = 0

        async def _load_one(i: int, key: ObjectKey) -> None:
            nonlocal read_runs, read_bytes
            read_runs += 1
            file_path = self._key_to_path(key)
            try:
                dst_buf: Union[bytes, memoryview] = objects[i].byte_array
                expected = len(dst_buf)
                num_read: Optional[int] = None

                # O_DIRECT path (sync, via executor)
                if self._use_odirect:
                    num_read = await self._loop.run_in_executor(
                        None,
                        self._read_with_odirect,
                        file_path,
                        dst_buf,
                    )
                    read_bytes += num_read
                    if num_read != expected:
                        logger.warning(
                            "Incomplete O_DIRECT read for %s: expected %d, got %d",
                            file_path.name,
                            expected,
                            num_read or 0,
                        )
                    else:
                        bitmap.set(i)
                        logger.debug(
                            "FSL2Adapter loaded key %s (%d bytes, O_DIRECT)",
                            file_path.name,
                            num_read,
                        )
                    return

                # Standard async path with optional
                # read-ahead
                expected = len(dst_buf)
                async with aiofiles.open(file_path, "rb") as f:
                    if self._read_ahead_size is None:
                        num_read = await _async_readinto_full(f, dst_buf)
                    else:
                        if not isinstance(dst_buf, memoryview):
                            dst_buf = memoryview(dst_buf)
                        # Trigger readahead with a
                        # small initial read
                        ra = self._read_ahead_size
                        n_head = await _async_readinto_full(f, dst_buf[:ra])
                        if n_head == ra:
                            n_tail = await _async_readinto_full(f, dst_buf[ra:])
                            num_read = n_head + n_tail
                        else:
                            num_read = n_head

                    read_bytes += num_read
                    if num_read != expected:
                        logger.warning(
                            "Incomplete read for %s: expected %d, got %d",
                            file_path.name,
                            expected,
                            num_read,
                        )
                        return

                    bitmap.set(i)
                    logger.debug(
                        "FSL2Adapter loaded key %s (%d bytes)",
                        file_path.name,
                        num_read,
                    )
            except FileNotFoundError:
                return
            except Exception:
                logger.exception(
                    "FSL2Adapter failed to load %s",
                    file_path,
                )

        locations: list[Location | None] = [None] * len(keys)
        if self._extents is not None:
            with self._extents.open_extent_snapshot(
                keys,
                use_odirect=self._use_odirect,
                path_recorder=self._record_extent_path,
            ) as (locations, read):
                loaded, extent_runs, extent_bytes = await self._load_extents(
                    locations,
                    objects,
                    layer_index,
                    layer_count,
                    read_run=partial(self._read_extent_run, read=read),
                )
            read_runs += extent_runs
            read_bytes += extent_bytes
            for i in loaded:
                bitmap.set(i)

        legacy = (
            [i for i, loc in enumerate(locations) if loc is None]
            if layer_index is None
            else []
        )
        if read_slots is None:
            for i in legacy:
                await _load_one(i, keys[i])
        else:

            async def _bounded_load(i: int, key: ObjectKey) -> None:
                async with read_slots:
                    await _load_one(i, key)

            concurrency = self._config.flatcake_read_concurrency
            for start in range(0, len(legacy), concurrency):
                await asyncio.gather(
                    *(
                        _bounded_load(i, keys[i])
                        for i in legacy[start : start + concurrency]
                    )
                )

        loaded_keys = [keys[i] for i in bitmap.get_indices_list()]
        if loaded_keys:
            self._notify_keys_accessed(loaded_keys)

        with self._lock:
            self._completed_load_tasks[task_id] = bitmap
            self._read_runs += read_runs
            self._read_bytes += read_bytes
        self._load_efd.notify()

    async def _load_extents(
        self,
        locations: list[Location | None],
        objects: list[MemoryObj],
        layer_index: int | None,
        layer_count: int,
        *,
        read_run: Callable[[list[_ExtentSlice]], int] | None = None,
    ) -> tuple[list[int], int, int]:
        read_run = self._read_extent_run if read_run is None else read_run
        slots = self._read_slots
        concurrency = (
            self._config.flatcake_read_concurrency if slots is not None else 1
        )
        runs, expected_bytes = await self._loop.run_in_executor(
            None,
            _plan_extent_reads,
            locations,
            objects,
            layer_index,
            layer_count,
            concurrency,
        )
        if slots is None:
            # Keep the serial path on one executor thread without bouncing each
            # range through the event loop.
            amounts = await self._loop.run_in_executor(
                None, lambda: [read_run(run) for run in runs]
            )
        else:
            amounts = [0] * len(runs)
            pending = iter(enumerate(runs))

            async def read_ranges() -> None:
                for index, run in pending:
                    async with slots:
                        amounts[index] = await self._loop.run_in_executor(
                            None, read_run, run
                        )

            # Bound queued work per load and let each slot advance independently.
            # Drain every worker before reporting an error to the buffer owner.
            outcomes = await asyncio.gather(
                *(read_ranges() for _ in range(min(concurrency, len(runs)))),
                return_exceptions=True,
            )
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome

        bytes_by_object = [0] * len(locations)
        for run, remaining in zip(runs, amounts, strict=True):
            for loc, i, _ in run:
                if remaining < loc.size:
                    break
                bytes_by_object[i] += loc.size
                remaining -= loc.size
        loaded = [
            i for i, count in enumerate(expected_bytes)
            if count and bytes_by_object[i] == count
        ]
        return loaded, len(runs), sum(amounts)

    def _read_extent_run(
        self, run: list[_ExtentSlice], *, read: ExtentRead | None = None
    ) -> int:
        first = run[0][0]
        buffers = [buf for _, _, buf in run]
        direct = self._use_odirect and first.offset % self._os_disk_bs == 0 and all(
            self._odirect_usable(first.path, buf) for buf in buffers
        )
        try:
            if read is not None:
                return read(first, buffers, direct)
            return read_extent(
                first,
                buffers,
                direct=direct,
                path_recorder=self._record_extent_path,
            )
        except FileNotFoundError:
            return 0
        except OSError:
            logger.exception("FSL2Adapter failed to read extent %s", first.path)
            return 0

    def _record_extent_path(self, direct: bool, amount: int) -> None:
        """Count the actual file descriptor used for an extent read."""
        with self._lock:
            if direct:
                self._direct_read_runs += 1
                self._direct_read_bytes += amount
            else:
                self._buffered_read_runs += 1
                self._buffered_read_bytes += amount

    # ---- delete ---------------------------------------------------------

    async def _execute_delete(
        self, keys: list[ObjectKey]
    ) -> tuple[list[ObjectKey], list[int]]:
        """Unlink each key's file concurrently; return removed keys + sizes."""
        sem = asyncio.Semaphore(self._DELETE_CONCURRENCY)

        async def _delete_one(key: ObjectKey) -> tuple[ObjectKey, int] | None:
            file_path = self._key_to_path(key)
            async with sem:
                try:
                    size = (await aiofiles.os.stat(file_path)).st_size
                    await aiofiles.os.unlink(file_path)
                except FileNotFoundError:
                    return None
                except Exception:
                    logger.exception(
                        "FSL2Adapter failed to delete %s",
                        file_path,
                    )
                    return None
            return key, size

        removed = []
        if self._extents is not None:
            removed = await self._loop.run_in_executor(None, self._extents.delete, keys)
        removed_keys = {key for key, _ in removed}
        results = await asyncio.gather(
            *(_delete_one(k) for k in keys if k not in removed_keys)
        )

        deleted_keys: list[ObjectKey] = []
        deleted_sizes: list[int] = []
        for res in [*removed, *results]:
            if res is not None:
                key, size = res
                deleted_keys.append(key)
                deleted_sizes.append(size)
        return deleted_keys, deleted_sizes


# Self-register config type and adapter factory
register_l2_adapter_type("fs", FSL2AdapterConfig)


def _create_fs_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "Optional[L1MemoryDesc]" = None,
) -> L2AdapterInterface:
    """Create an FSL2Adapter from config."""
    return FSL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("fs", _create_fs_adapter)
