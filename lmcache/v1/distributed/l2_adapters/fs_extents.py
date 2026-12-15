# SPDX-License-Identifier: Apache-2.0
"""Process-local index and vectored I/O for append-only filesystem extents."""

# Standard
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
import errno
import fcntl
import hashlib
import json
import os
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey


_IOV_MAX = os.sysconf("SC_IOV_MAX")
if _IOV_MAX <= 0:
    _IOV_MAX = 16  # POSIX minimum
_DIRECT_IO_REFUSED_ERRNOS = frozenset({errno.EINVAL, errno.EOPNOTSUPP})
# Some NPU-pinned host allocations can receive buffered reads but are
# rejected by Linux's direct-I/O page mapping.
_DIRECT_READ_REFUSED_ERRNOS = _DIRECT_IO_REFUSED_ERRNOS | {errno.EFAULT}


def session_scope(key: ObjectKey) -> str | None:
    """Return an opaque storage group, separate from the cache key identity."""
    session = key.extra_attributes.get("lmcache.session_id")
    if not isinstance(session, str) or not 0 < len(session) <= 128:
        return None
    scope = (
        key.model_name, key.kv_rank, key.object_group_id, key.cache_salt,
        sorted(key.identity.tags.items()), session,
    )
    return hashlib.sha256(json.dumps(scope).encode()).hexdigest()


@dataclass(frozen=True)
class Location:
    """Storage for an immutable object, contiguous or split across layers."""

    path: Path
    offset: int
    size: int
    layer_major: tuple[int, int, int] | None = None

    def slices(
        self, buf: memoryview, layer_index: int | None = None, layer_count: int = 1
    ) -> Iterator[tuple["Location", memoryview]]:
        """Pair disk ranges with a full object or compact layer buffer."""
        if self.layer_major is None:
            if layer_index is None and len(buf) == self.size:
                yield self, buf
            return
        layers, planes, stride = self.layer_major
        part_size = self.size // (layers * planes)
        if layer_index is None:
            if len(buf) != self.size:
                return
            for layer in range(layers):
                for plane in range(planes):
                    disk = self.offset + (layer * planes + plane) * stride
                    mem = (plane * layers + layer) * part_size
                    yield (
                        Location(self.path, disk, part_size),
                        buf[mem : mem + part_size],
                    )
        elif (
            0 <= layer_index and layer_index + layer_count <= layers
            and len(buf) == layer_count * planes * part_size
        ):
            for plane in range(planes):
                for layer in range(layer_index, layer_index + layer_count):
                    disk = self.offset + (layer * planes + plane) * stride
                    mem = (plane * layer_count + layer - layer_index) * part_size
                    yield (
                        Location(self.path, disk, part_size),
                        buf[mem : mem + part_size],
                    )

    @property
    def end(self) -> int:
        """Return the exclusive file offset of the object's last byte."""
        if self.layer_major is None:
            return self.offset + self.size
        layers, planes, stride = self.layer_major
        parts = layers * planes
        return self.offset + (parts - 1) * stride + self.size // parts


ExtentRead = Callable[[Location, list[memoryview], bool], int]
ExtentPathRecorder = Callable[[bool, int], None]


def _vector_io(
    call: Callable[[int, list[memoryview], int], int],
    fd: int,
    buffers: list[memoryview],
    offset: int,
) -> int:
    """Transfer a contiguous vector, retrying partial transfers until EOF."""
    transferred = 0
    index = 0
    used = 0
    while index < len(buffers):
        window = buffers[index : index + _IOV_MAX]
        if used:
            window[0] = window[0][used:]
        amount = call(fd, window, offset)
        if amount <= 0:
            break
        transferred += amount
        offset += amount
        used += amount
        while index < len(buffers) and used >= len(buffers[index]):
            used -= len(buffers[index])
            index += 1
    return transferred


def _records(entries: dict[ObjectKey, Location]) -> Iterator[dict[str, object]]:
    """Serialize the full key identity independently of its filesystem name."""
    for key, location in entries.items():
        record: dict[str, object] = {
            "hash": key.chunk_hash.hex(),
            "model": key.model_name,
            "rank": key.kv_rank,
            "group": key.object_group_id,
            "salt": key.cache_salt,
            "tags": dict(key.identity.tags),
            # Older readers skip split objects.
            "offset": location.offset if location.layer_major is None else -1,
            "size": location.size,
        }
        if location.layer_major is not None:
            record["layer_major"] = [location.offset, *location.layer_major]
        yield record


def _transfer(
    path: Path,
    flags: int,
    call: Callable[[int, list[memoryview], int], int],
    buffers: list[memoryview],
    offset: int,
    *,
    direct: bool,
    refused_errnos: frozenset[int] = _DIRECT_IO_REFUSED_ERRNOS,
    path_recorder: ExtentPathRecorder | None = None,
) -> int:
    """Retry on filesystems that reject direct I/O for this transfer."""
    def transfer(open_flags: int) -> int:
        fd = os.open(path, open_flags)
        try:
            return _vector_io(call, fd, buffers, offset)
        finally:
            os.close(fd)

    if direct and hasattr(os, "O_DIRECT"):
        try:
            amount = transfer(flags | os.O_DIRECT)
        except OSError as error:
            if error.errno not in refused_errnos:
                raise
        else:
            if path_recorder is not None:
                path_recorder(True, amount)
            return amount
    amount = transfer(flags)
    if path_recorder is not None:
        path_recorder(False, amount)
    return amount


class FSExtents:
    """Maintain immutable object ranges and an atomically replaced index per file.

    A single process owns the directory. Each offset is published after the
    payload is written. Deleting one key leaves offsets of live keys intact.
    """

    def __init__(self, path: Path) -> None:
        """Open the index and recover published extents under exclusive ownership."""
        self._path = path
        path.mkdir(exist_ok=True)
        self._owner = (path / "owner.lock").open("a+b")
        self._lock = threading.Lock()
        self._mutation_lock = threading.Lock()
        self._index: dict[ObjectKey, Location] = {}
        self._files: dict[Path, dict[ObjectKey, Location]] = {}
        self._scopes: dict[Path, str] = {}
        self._tails: dict[tuple[str, bool], Path] = {}
        # Only preallocated files need a logical end distinct from st_size.
        self._reserved_ends: dict[Path, int] = {}
        try:
            fcntl.flock(self._owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._recover()
        except BaseException:
            self._owner.close()
            raise

    def locations(self, keys: Iterable[ObjectKey]) -> list[Location | None]:
        """Snapshot the indexed locations in caller order."""
        with self._lock:
            return [self._index.get(key) for key in keys]

    def open_layer_snapshot(
        self,
        keys: Iterable[ObjectKey],
        *,
        use_odirect: bool,
        expected_geometry: tuple[int, int, int] | None = None,
        path_recorder: ExtentPathRecorder | None = None,
    ) -> AbstractContextManager[tuple[list[Location | None], ExtentRead]]:
        """Hold the original inode of each layer-major extent until exit.

        Resolve indices and open files under the same lock used for deletion.
        An open inode survives unlink and preserves every published offset.
        With expected geometry (layers, planes, object bytes), reject an
        incomplete snapshot before yielding any file ranges.
        The optional recorder receives the final read path and bytes returned.
        """
        return self._open_snapshot(
            keys,
            use_odirect=use_odirect,
            layers_only=True,
            expected_geometry=expected_geometry,
            path_recorder=path_recorder,
        )

    def open_extent_snapshot(
        self,
        keys: Iterable[ObjectKey],
        *,
        use_odirect: bool,
        path_recorder: ExtentPathRecorder | None = None,
    ) -> AbstractContextManager[tuple[list[Location | None], ExtentRead]]:
        """Hold one descriptor pair per extent file during a load task.

        Args:
            keys: Objects to resolve in caller order.
            use_odirect: Whether to open a direct-I/O descriptor when supported.
            path_recorder: Optional callback receiving the actual path and bytes
                returned for each successful range read.

        Yields:
            The resolved locations and a reader that uses the pinned descriptors.

        Notes:
            The descriptors keep the inode stable while a load task is in flight,
            so deletion can publish a replacement without changing this read.
        """
        return self._open_snapshot(
            keys,
            use_odirect=use_odirect,
            layers_only=False,
            expected_geometry=None,
            path_recorder=path_recorder,
        )

    @contextmanager
    def _open_snapshot(
        self,
        keys: Iterable[ObjectKey],
        *,
        use_odirect: bool,
        layers_only: bool,
        expected_geometry: tuple[int, int, int] | None,
        path_recorder: ExtentPathRecorder | None,
    ) -> Iterator[tuple[list[Location | None], ExtentRead]]:
        with ExitStack() as files:
            descriptors: dict[Path, tuple[int, int | None]] = {}
            open_errors: dict[Path, tuple[int | None, str | None]] = {}
            direct_flag = getattr(os, "O_DIRECT", 0) if use_odirect else 0
            file_sizes: dict[Path, int] = {}
            locations: list[Location | None] = []
            with self._lock:
                for key in keys:
                    loc = self._index.get(key)
                    if loc is None or (layers_only and loc.layer_major is None):
                        if expected_geometry is not None:
                            raise ValueError("missing object in layer-major snapshot")
                        locations.append(None)
                        continue
                    if expected_geometry is not None:
                        assert loc.layer_major is not None
                        layers, planes, _ = loc.layer_major
                        if (layers, planes, loc.size) != expected_geometry:
                            raise ValueError(
                                "incompatible layer-major snapshot geometry"
                            )
                    if loc.path not in descriptors and loc.path not in open_errors:
                        try:
                            buffered = os.open(loc.path, os.O_RDONLY)
                            files.callback(os.close, buffered)
                            if expected_geometry is not None:
                                file_sizes[loc.path] = os.fstat(buffered).st_size
                            direct = None
                            if direct_flag:
                                try:
                                    direct = os.open(
                                        loc.path, os.O_RDONLY | direct_flag
                                    )
                                except OSError as error:
                                    if error.errno not in _DIRECT_IO_REFUSED_ERRNOS:
                                        if layers_only:
                                            raise
                                else:
                                    files.callback(os.close, direct)
                            descriptors[loc.path] = buffered, direct
                        except OSError as error:
                            if layers_only:
                                raise
                            open_errors[loc.path] = (error.errno, error.strerror)
                    if expected_geometry is not None and loc.end > file_sizes[loc.path]:
                        raise ValueError("truncated extent in layer-major snapshot")
                    locations.append(loc)

            def read(loc: Location, buffers: list[memoryview], use_direct: bool) -> int:
                error = open_errors.get(loc.path)
                if error is not None:
                    raise OSError(*error, loc.path)
                buffered, direct = descriptors[loc.path]
                if use_direct and direct is not None:
                    try:
                        amount = _vector_io(os.preadv, direct, buffers, loc.offset)
                    except OSError as error:
                        if error.errno not in _DIRECT_READ_REFUSED_ERRNOS:
                            raise
                    else:
                        if path_recorder is not None:
                            path_recorder(True, amount)
                        return amount
                amount = _vector_io(os.preadv, buffered, buffers, loc.offset)
                if path_recorder is not None:
                    path_recorder(False, amount)
                return amount

            yield locations, read

    def stats(self) -> tuple[int, int]:
        """Return the number of indexed objects and extent files."""
        with self._lock:
            return len(self._index), len(self._files)

    def entries(self) -> list[tuple[ObjectKey, int]]:
        """Return the recovered keys and their logical payload sizes."""
        with self._lock:
            return [(key, loc.size) for key, loc in self._index.items()]

    def store(
        self,
        pairs: list[tuple[ObjectKey, memoryview]],
        *,
        direct: bool,
        scope: str | None = None,
        max_bytes: int = 0,
        alignment: int = 1,
        preallocate: bool = False,
        layer_major: tuple[int, int] | None = None,
    ) -> list[tuple[ObjectKey, int]]:
        """Append a new extent of previously absent objects and publish its index."""
        with self._mutation_lock:
            pending: dict[ObjectKey, memoryview] = {}
            with self._lock:
                for key, buf in pairs:
                    if key not in self._index:
                        pending.setdefault(key, buf)
            if not pending:
                return []

            total = sum(map(len, pending.values()))
            tail_key = (scope, layer_major is not None) if scope is not None else None
            tail = self._tails.get(tail_key) if tail_key is not None else None
            start = 0
            if tail is not None:
                tail_size = self._reserved_ends.get(tail)
                if tail_size is None:
                    tail_size = tail.stat().st_size
                if tail_size + total <= max_bytes:
                    start = tail_size
                else:
                    tail = None
            path = tail if tail is not None else self._path / f"{uuid4().hex}.extent"
            offset = start
            existing = self._files[tail] if tail is not None else {}
            entries: dict[ObjectKey, Location] = {}
            write_buffers = list(pending.values())
            if layer_major is None:
                for key, buf in pending.items():
                    entries[key] = Location(path, offset, len(buf))
                    offset += len(buf)
            else:
                layers, planes = layer_major
                part_count = layers * planes
                obj_size = len(write_buffers[0])
                part_size = obj_size // part_count
                stride = part_size * len(pending)
                for i, key in enumerate(pending):
                    entries[key] = Location(
                        path, start + i * part_size, obj_size, (layers, planes, stride)
                    )
                objects = write_buffers
                write_buffers = []
                for layer in range(layers):
                    for plane in range(planes):
                        begin = (plane * layers + layer) * part_size
                        write_buffers.extend(
                            buf[begin : begin + part_size] for buf in objects
                        )
                direct = direct and part_size % alignment == 0
                offset = start + total

            reserved = path in self._reserved_ends
            if tail is None:
                path.touch(mode=0o600, exist_ok=False)
            try:
                if (
                    tail is None and scope is not None
                    and preallocate and max_bytes > total
                ):
                    reserved = self._reserve(path, max_bytes)
                written = _transfer(
                    path, os.O_WRONLY, os.pwritev, write_buffers, start,
                    direct=direct and start % alignment == 0,
                )
                if written != total:
                    raise OSError(errno.EIO, "incomplete extent write")
                combined = existing | entries
                self._publish(
                    path, combined, scope,
                    reserved_end=offset if reserved else None,
                )
            except BaseException:
                if tail is None:
                    path.unlink(missing_ok=True)
                elif not reserved:
                    try:
                        os.truncate(path, start)
                    except OSError:
                        if tail_key is not None:
                            self._tails.pop(tail_key, None)
                raise
            with self._lock:
                self._files[path] = combined
                self._index.update(entries)
                if reserved:
                    self._reserved_ends[path] = offset
                if tail_key is not None and scope is not None:
                    self._scopes[path] = scope
                    self._tails[tail_key] = path
            return [(key, loc.size) for key, loc in entries.items()]

    def delete(self, keys: Iterable[ObjectKey]) -> list[tuple[ObjectKey, int]]:
        """Remove keys and reclaim files once their final key is deleted."""
        removed: list[tuple[ObjectKey, int]] = []
        with self._mutation_lock, self._lock:
            by_path: dict[Path, set[ObjectKey]] = defaultdict(set)
            for key in keys:
                loc = self._index.get(key)
                if loc is not None:
                    by_path[loc.path].add(key)
            for path, group in by_path.items():
                entries = self._files[path]
                retain = {key: loc for key, loc in entries.items() if key not in group}
                if retain:
                    self._publish(
                        path, retain, self._scopes.get(path),
                        reserved_end=self._reserved_ends.get(path),
                    )
                    self._files[path] = retain
                else:
                    path.with_suffix(".json").unlink(missing_ok=True)
                    del self._files[path]
                    self._reserved_ends.pop(path, None)
                    scope = self._scopes.pop(path, None)
                    if scope is not None:
                        tail_key = (
                            scope,
                            next(iter(entries.values())).layer_major is not None,
                        )
                        if self._tails.get(tail_key) == path:
                            del self._tails[tail_key]
                for key in group:
                    removed.append((key, self._index.pop(key).size))
                if not retain:
                    path.unlink(missing_ok=True)
        return removed

    def close(self) -> None:
        """Release exclusive ownership after all I/O has drained."""
        self._owner.close()

    @staticmethod
    def _reserve(path: Path, size: int) -> bool:
        """Reserve physical space where the filesystem supports it."""
        allocate = getattr(os, "posix_fallocate", None)
        if allocate is None:
            return False
        with path.open("r+b") as file:
            try:
                allocate(file.fileno(), 0, size)
            except OSError as error:
                if error.errno not in (errno.EOPNOTSUPP, errno.ENOSYS):
                    raise
                return False
        return True

    def _publish(
        self,
        path: Path,
        entries: dict[ObjectKey, Location],
        scope: str | None,
        *,
        reserved_end: int | None,
    ) -> None:
        index = path.with_suffix(".json")
        temp = path.with_suffix(".tmp")
        try:
            metadata = {"scope": scope, "objects": list(_records(entries))}
            if reserved_end is not None:
                metadata["reserved_end"] = reserved_end
            temp.write_text(json.dumps(metadata, separators=(",", ":")))
            os.replace(temp, index)
        finally:
            temp.unlink(missing_ok=True)

    def _recover(self) -> None:
        for index in sorted(
            self._path.glob("*.json"), key=lambda p: p.stat().st_mtime_ns
        ):
            path = index.with_suffix(".extent")
            if not path.is_file():
                continue
            file_size = path.stat().st_size
            entries: dict[ObjectKey, Location] = {}
            metadata = json.loads(index.read_text())
            scope = metadata["scope"] if isinstance(metadata, dict) else None
            reserved_end = (
                metadata.get("reserved_end") if isinstance(metadata, dict) else None
            )
            if type(reserved_end) is not int or not 0 < reserved_end <= file_size:
                reserved_end = None
            records = metadata["objects"] if isinstance(metadata, dict) else metadata
            for record in records:
                key = ObjectKey(
                    bytes.fromhex(record["hash"]),
                    record["model"],
                    record["rank"],
                    record["group"],
                    record["salt"],
                    tags=record["tags"],
                )
                offset, size = record["offset"], record["size"]
                if "layer_major" in record:
                    offset, layers, planes, stride = record["layer_major"]
                    parts = layers * planes
                    if (
                        layers <= 0 or planes not in (1, 2) or size <= 0
                        or size % parts or stride < size // parts
                    ):
                        continue
                    loc = Location(path, offset, size, (layers, planes, stride))
                else:
                    loc = Location(path, offset, size)
                if 0 <= loc.offset < loc.end <= (reserved_end or file_size):
                    entries[key] = loc
            if entries:
                published_end = max(loc.end for loc in entries.values())
                if reserved_end is not None:
                    self._reserved_ends[path] = reserved_end
                elif published_end < file_size:
                    os.truncate(path, published_end)
            self._files[path] = entries
            self._index.update(entries)
            if scope is not None and entries:
                self._scopes[path] = scope
                tail_key = (scope, next(iter(entries.values())).layer_major is not None)
                self._tails[tail_key] = path


def read_extent(
    loc: Location,
    buffers: list[memoryview],
    *,
    direct: bool,
    path_recorder: ExtentPathRecorder | None = None,
) -> int:
    """Read adjacent objects into their caller-owned buffers.

    The optional recorder receives the final read path and bytes returned.
    """
    return _transfer(
        loc.path,
        os.O_RDONLY,
        os.preadv,
        buffers,
        loc.offset,
        direct=direct,
        refused_errnos=_DIRECT_READ_REFUSED_ERRNOS,
        path_recorder=path_recorder,
    )
