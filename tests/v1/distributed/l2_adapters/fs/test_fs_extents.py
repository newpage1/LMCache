# SPDX-License-Identifier: Apache-2.0
"""Read and reclaim objects stored together in a filesystem extent."""

# Standard
from contextlib import ExitStack
from pathlib import Path
from typing import cast
import errno
import os
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_extents import FSExtents, read_extent
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj, MemoryObjMetadata, TensorMemoryObj


class Buffer:
    def __init__(self, contents: bytes) -> None:
        self.byte_array = bytearray(contents)

    def get_size(self) -> int:
        return len(self.byte_array)


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("buffer_fault", [False, True])
def test_extent_read_reports_actual_io_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, snapshot: bool, buffer_fault: bool
) -> None:
    key = ObjectKey(b"layer", "test", 0)
    extents = FSExtents(tmp_path)
    extents.store(
        [(key, memoryview(b"aabbccdd"))],
        direct=False,
        scope=None,
        max_bytes=64,
        layer_major=(2, 2),
    )
    direct_flag = getattr(os, "O_DIRECT", 1 << 29)
    real_open = os.open
    real_preadv = os.preadv
    direct_fds: set[int] = set()
    reads: list[bool] = []
    paths: list[tuple[bool, int]] = []

    def record(direct: bool, size: int) -> None:
        paths.append((direct, size))

    def open_without_direct_io(path, flags, *args):
        fd = real_open(path, flags & ~direct_flag, *args)
        direct_fds.discard(fd)
        if flags & direct_flag:
            direct_fds.add(fd)
        return fd

    def read_rejecting_direct_destination(fd, buffers, offset):
        direct = fd in direct_fds
        reads.append(direct)
        if direct and buffer_fault:
            raise OSError(errno.EFAULT, os.strerror(errno.EFAULT))
        return real_preadv(fd, buffers, offset)

    with ExitStack() as cleanup, monkeypatch.context() as patch:
        cleanup.callback(extents.close)
        patch.setattr(os, "O_DIRECT", direct_flag, raising=False)
        patch.setattr(os, "open", open_without_direct_io)
        patch.setattr(os, "preadv", read_rejecting_direct_destination)
        output = bytearray(2)
        destinations = [memoryview(output)]
        if snapshot:
            with extents.open_layer_snapshot(
                [key], use_odirect=True, expected_geometry=(2, 2, 8),
                path_recorder=record,
            ) as (locations, read):
                assert locations[0] is not None
                assert read(locations[0], destinations, True) == 2
        else:
            (location,) = extents.locations([key])
            assert location is not None
            assert read_extent(
                location, destinations, direct=True, path_recorder=record
            ) == 2
        assert reads == ([True, False] if buffer_fault else [True])
        assert paths == [(not buffer_fault, 2)]
        assert output == b"aa"


def test_failed_session_append_truncates_unpublished_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extents = FSExtents(tmp_path)
    first = ObjectKey(b"first", "test", 0)
    second = ObjectKey(b"second", "test", 0)
    try:
        extents.store(
            [(first, memoryview(b"a" * 4))],
            direct=False,
            scope="session",
            max_bytes=64,
        )
        path = next(tmp_path.glob("*.extent"))
        original = os.pwritev

        def short_write(fd: int, buffers: list[memoryview], offset: int) -> int:
            original(fd, [buffers[0][:1]], offset)
            return 0

        monkeypatch.setattr(os, "pwritev", short_write)
        with pytest.raises(OSError):
            extents.store(
                [(second, memoryview(b"b" * 4))],
                direct=False,
                scope="session",
                max_bytes=64,
            )
        assert path.stat().st_size == 4
        monkeypatch.setattr(os, "pwritev", original)
        stored = extents.store(
            [(second, memoryview(b"b" * 4))],
            direct=False,
            scope="session",
            max_bytes=64,
        )
        assert stored == [(second, 4)]
        assert path.stat().st_size == 8
    finally:
        extents.close()

    # A process exit between data write and sidecar publication leaves a tail.
    with path.open("ab") as file:
        file.write(b"unpublished")
    reopened = FSExtents(tmp_path)
    try:
        assert path.read_bytes() == b"aaaabbbb"
        assert reopened.locations([first, second])[1].offset == 4
    finally:
        reopened.close()


def _store(adapter: FSL2Adapter, keys: list[ObjectKey]) -> None:
    inputs = [Buffer(key.chunk_hash * 4096) for key in keys]
    _store_objects(adapter, keys, cast("list[MemoryObj]", inputs))


def _store_objects(
    adapter: FSL2Adapter, keys: list[ObjectKey], objects: list[MemoryObj]
) -> None:
    task = adapter.submit_store_task(keys, objects)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = adapter.pop_completed_store_tasks().get(task)
        if result is not None:
            assert result.is_successful()
            return
        time.sleep(0.01)
    pytest.fail("store did not complete")


@pytest.mark.parametrize("short_read", [False, True])
def test_layer_major_extent_round_trip_with_old_objects(
    tmp_path: Path, short_read: bool
) -> None:
    opts = {"base_path": str(tmp_path), "flatcake_extent_bytes": 8192}
    keys = [ObjectKey(bytes([i]), "test", 0) for i in range(4)]
    shape = torch.Size((2, 2, 1, 2))

    def tensor_obj(data: bytes) -> TensorMemoryObj:
        return TensorMemoryObj(
            torch.tensor(list(data), dtype=torch.uint8),
            MemoryObjMetadata(
                shape, torch.uint8, 0, len(data), 1,
                shapes=[shape], dtypes=[torch.uint8],
            ),
            parent_allocator=None,
        )

    adapter = FSL2Adapter(FSL2AdapterConfig.from_dict(opts))
    try:
        _store_objects(adapter, keys[:1], [tensor_obj(b"old-data")])
    finally:
        adapter.close()

    adapter = FSL2Adapter(
        FSL2AdapterConfig.from_dict({**opts, "flatcake_layer_major": True})
    )
    try:
        _store_objects(
            adapter, keys[1:3], [tensor_obj(b"aabbccdd"), tensor_obj(b"11223344")]
        )
        assert {p.read_bytes() for p in tmp_path.rglob("*.extent")} == {
            b"old-data", b"aa11cc33bb22dd44",
        }
    finally:
        adapter.close()

    adapter = FSL2Adapter(FSL2AdapterConfig.from_dict(opts))
    try:
        if short_read:
            split_file = next(
                p for p in tmp_path.rglob("*.extent") if p.stat().st_size == 16
            )
            os.truncate(split_file, 14)
        outputs = [tensor_obj(bytes(8)) for _ in keys]
        task = adapter.submit_load_task(
            [keys[i] for i in (2, 3, 0, 1)], list(outputs)
        )
        deadline = time.monotonic() + 5
        result = adapter.query_load_result(task)
        while result is None and time.monotonic() < deadline:
            time.sleep(0.01)
            result = adapter.query_load_result(task)
        assert result is not None
        expected = {2: b"old-data", 3: b"aabbccdd"}
        if not short_read:
            expected[0] = b"11223344"
        assert result.get_indices_list() == sorted(expected)
        assert all(bytes(outputs[i].byte_array) == data for i, data in expected.items())
    finally:
        adapter.close()


@pytest.mark.parametrize("short_read", [False, True])
@pytest.mark.parametrize("layer_count", [1, 2])
def test_layer_load_reads_only_selected_planes(
    tmp_path: Path, short_read: bool, layer_count: int
) -> None:
    opts = {"base_path": str(tmp_path), "flatcake_extent_bytes": 8192}
    keys = [ObjectKey(bytes([i]), "test", 0) for i in range(4)]
    shape = torch.Size((2, 2, 1, 2))

    def source(data: bytes) -> TensorMemoryObj:
        return TensorMemoryObj(
            torch.tensor(list(data), dtype=torch.uint8),
            MemoryObjMetadata(
                shape, torch.uint8, 0, len(data), 1,
                shapes=[shape], dtypes=[torch.uint8],
            ),
            parent_allocator=None,
        )

    legacy = FSL2Adapter(FSL2AdapterConfig.from_dict(opts))
    try:
        _store(legacy, keys[2:3])
    finally:
        legacy.close()

    writer = FSL2Adapter(
        FSL2AdapterConfig.from_dict({**opts, "flatcake_layer_major": True})
    )
    try:
        _store_objects(writer, keys[:2], [source(b"aabbccdd"), source(b"11223344")])
    finally:
        writer.close()

    reader = FSL2Adapter(FSL2AdapterConfig.from_dict(opts))
    try:
        if short_read:
            path = next(p for p in tmp_path.rglob("*.extent") if p.stat().st_size == 16)
            os.truncate(path, 15)
        start = 2 - layer_count
        outputs = [Buffer(bytes(4 * layer_count)) for _ in keys]
        kwargs = {"layer_count": layer_count} if layer_count > 1 else {}
        task = reader.submit_load_layer_task(
            [keys[i] for i in (1, 2, 0, 3)],
            cast("list[MemoryObj]", outputs),
            layer_index=start,
            **kwargs,
        )
        deadline = time.monotonic() + 5
        result = reader.query_load_result(task)
        while result is None and time.monotonic() < deadline:
            time.sleep(0.01)
            result = reader.query_load_result(task)
        assert result is not None
        assert result.get_indices_list() == ([2] if short_read else [0, 2])
        assert bytes(outputs[2].byte_array) == (b"bbdd" if start else b"aabbccdd")
        assert bytes(outputs[1].byte_array) == bytes(outputs[3].byte_array) == bytes(
            4 * layer_count
        )
        if not short_read:
            assert bytes(outputs[0].byte_array) == (b"2244" if start else b"11223344")
        status = reader.report_status()
        assert status["read_bytes"] == 8 * layer_count - int(short_read)
        assert status["read_runs"] == 1
        assert status["extent_buffered_read_bytes"] == status["read_bytes"]
        assert status["extent_buffered_read_runs"] == 1
        assert status["extent_direct_read_bytes"] == 0
        assert status["extent_direct_read_runs"] == 0
    finally:
        reader.close()


def test_layer_reader_survives_extent_deletion_and_replacement(tmp_path: Path) -> None:
    key = ObjectKey(b"session", "test", 0)
    shape = torch.Size((2, 2, 1, 2))
    config = FSL2AdapterConfig.from_dict({
        "base_path": str(tmp_path),
        "flatcake_extent_bytes": 8192,
        "flatcake_layer_major": True,
    })

    def source(data: bytes) -> TensorMemoryObj:
        return TensorMemoryObj(
            torch.tensor(list(data), dtype=torch.uint8),
            MemoryObjMetadata(
                shape, torch.uint8, 0, len(data), 1,
                shapes=[shape], dtypes=[torch.uint8],
            ),
            parent_allocator=None,
        )

    adapter = FSL2Adapter(config)
    try:
        _store_objects(adapter, [key], [source(b"aabbccdd")])
        original = next(tmp_path.rglob("*.extent"))
        outputs = [Buffer(bytes(4))]
        buffers = cast("list[MemoryObj]", outputs)
        with adapter.open_layer_reader([key], expected_geometry=(2, 2, 8)) as read:
            assert read(buffers, 0, 1).get_indices_list() == [0]
            assert bytes(outputs[0].byte_array) == b"aacc"
            adapter.delete([key])
            assert adapter.report_status()["extent_keys"] == 0
            _store_objects(adapter, [key], [source(b"11223344")])
            assert read(buffers, 1, 1).get_indices_list() == [0]
            assert bytes(outputs[0].byte_array) == b"bbdd"
            with adapter.open_layer_reader([key]) as read_replacement:
                assert read_replacement(buffers, 1, 1).get_indices_list() == [0]
                assert bytes(outputs[0].byte_array) == b"2244"
        assert not original.exists()
        with pytest.raises(RuntimeError, match="closed"):
            read(buffers, 0, 1)
    finally:
        adapter.close()


@pytest.mark.parametrize("case", ["missing", "legacy", "geometry", "truncated"])
def test_strict_layer_reader_rejects_incomplete_prefix(
    tmp_path: Path, case: str
) -> None:
    opts = {"base_path": str(tmp_path), "flatcake_extent_bytes": 8192}
    key = ObjectKey(b"layer", "test", 0)
    missing_key = ObjectKey(b"missing", "test", 0)
    shape = torch.Size((2, 2, 1, 2))
    obj = TensorMemoryObj(
        torch.arange(8, dtype=torch.uint8),
        MemoryObjMetadata(
            shape, torch.uint8, 0, 8, 1, shapes=[shape], dtypes=[torch.uint8]
        ),
        parent_allocator=None,
    )
    adapter = FSL2Adapter(
        FSL2AdapterConfig.from_dict({**opts, "flatcake_layer_major": True})
    )
    try:
        _store_objects(adapter, [key], [obj])
        if case == "legacy":
            _store(adapter, [missing_key])
        if case == "truncated":
            os.truncate(next(tmp_path.rglob("*.extent")), 7)
        keys = [key, missing_key] if case in ("missing", "legacy") else [key]
        geometry = (4, 2, 8) if case == "geometry" else (2, 2, 8)
        with pytest.raises(ValueError, match="layer-major snapshot"):
            with adapter.open_layer_reader(keys, expected_geometry=geometry):
                pytest.fail("incomplete prefix admitted before performing any I/O")
        assert adapter.report_status()["read_bytes"] == 0
    finally:
        adapter.close()


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires fallocate")
def test_preallocated_session_reuses_reserved_tail(tmp_path: Path) -> None:
    keys = [ObjectKey(bytes([i]), "test", 0) for i in range(3)]
    scope = "session"
    payload = memoryview(b"kv" * 2048)
    extents = FSExtents(tmp_path)
    try:
        extents.store(
            [(keys[0], payload)], direct=False, scope=scope, max_bytes=8192,
            preallocate=True,
        )
        path = next(tmp_path.glob("*.extent"))
        assert path.stat().st_size == 8192
        with path.open("r+b") as file:
            file.seek(4096)
            file.write(b"incomplete")
    finally:
        extents.close()

    extents = FSExtents(tmp_path)
    try:
        assert extents.locations(keys[1:]) == [None, None]
        extents.store(
            [(key, payload) for key in keys[1:2]],
            direct=False, scope=scope, max_bytes=8192, preallocate=True,
        )
        location = extents.locations(keys)[1]
        assert location is not None
        assert (location.path, location.offset) == (path, 4096)
        assert path.read_bytes() == bytes(payload) * 2
        extents.store(
            [(keys[2], payload)], direct=False, scope=scope, max_bytes=8192,
            preallocate=True,
        )
        assert extents.stats() == (3, 2)
        extents.delete(keys)
        assert not list(tmp_path.glob("*.extent"))
    finally:
        extents.close()


def test_interleaved_sessions_append_across_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = FSL2AdapterConfig.from_dict(
        {
            "base_path": str(tmp_path),
            "flatcake_extent_bytes": 8192,
            "flatcake_session_extents": True,
        }
    )

    def key(i: int, session: str, salt: str = "") -> ObjectKey:
        return ObjectKey(
            bytes([i]), "test", 0, cache_salt=salt,
            extra_attributes={"lmcache.session_id": session},
        )

    a0, a1, a2 = [key(i, "a") for i in range(1, 4)]
    b0, b1 = key(4, "b"), key(5, "b")
    tenant = key(6, "a", "tenant")
    adapter = FSL2Adapter(config)
    try:
        _store(adapter, [a0, b0])
        assert adapter.report_status()["extent_files"] == 2
    finally:
        adapter.close()

    adapter = FSL2Adapter(config)
    try:
        _store(adapter, [a1, b1, tenant])
        assert adapter.report_status()["extent_files"] == 3
        _store(adapter, [a2])
        assert adapter.report_status()["extent_files"] == 4
        locations_read: list[tuple[int, int]] = []
        preadv = os.preadv

        def observe(fd: int, buffers: list[memoryview], offset: int) -> int:
            locations_read.append((len(buffers), offset))
            return preadv(fd, buffers, offset)

        monkeypatch.setattr(os, "preadv", observe)
        output = [Buffer(bytes(4096)), Buffer(bytes(4096))]
        # The session hint is storage metadata only. A later lookup can omit it.
        keys = [ObjectKey(identity=k.identity) for k in (a1, a0)]
        task = adapter.submit_load_task(keys, cast("list[MemoryObj]", output))
        deadline = time.monotonic() + 5
        result = adapter.query_load_result(task)
        while result is None and time.monotonic() < deadline:
            time.sleep(0.01)
            result = adapter.query_load_result(task)
        assert result is not None and result.get_indices_list() == [0, 1]
        assert locations_read == [(2, 0)]
        assert [item.byte_array for item in output] == [
            a1.chunk_hash * 4096, a0.chunk_hash * 4096
        ]
    finally:
        adapter.close()


def test_parallel_extent_reads_preserve_order_and_short_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = [ObjectKey(bytes([i]), "test", 0) for i in range(1, 5)]
    config = FSL2AdapterConfig.from_dict({
        "base_path": str(tmp_path),
        "flatcake_extent_bytes": 16384,
        "flatcake_enabled": True,
        "flatcake_read_concurrency": 2,
    })
    adapter = FSL2Adapter(config)
    try:
        _store(adapter, keys)
        assert len(list(tmp_path.rglob("*.extent"))) == 1
        preadv = os.preadv
        barrier = threading.Barrier(2, timeout=1)
        offsets: list[int] = []

        def read(fd: int, buffers: list[memoryview], offset: int) -> int:
            offsets.append(offset)
            if offset == 12288:
                return 0
            barrier.wait()
            if offset == 8192:
                return preadv(fd, buffers[:1], offset)
            return preadv(fd, buffers, offset)

        monkeypatch.setattr(os, "preadv", read)
        outputs = [Buffer(bytes(4096)) for _ in keys]
        task = adapter.submit_load_task(keys[::-1], cast("list[MemoryObj]", outputs))
        deadline = time.monotonic() + 5
        while (hits := adapter.query_load_result(task)) is None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert hits.get_indices_list() == [1, 2, 3]
        assert sorted(offsets) == [0, 8192, 12288]
        assert [bytes(o.byte_array) for o in outputs] == [
            bytes(4096), b"\x03" * 4096, b"\x02" * 4096, b"\x01" * 4096,
        ]
    finally:
        adapter.close()


@pytest.mark.parametrize("concurrency", [8, 16])
def test_extent_read_slots_above_eight_preserve_contiguous_read_ranges(
    tmp_path: Path, concurrency: int
) -> None:
    keys = [ObjectKey(bytes([i]), "test", 0) for i in range(16)]
    adapter = FSL2Adapter(
        FSL2AdapterConfig(
            str(tmp_path),
            flatcake_extent_bytes=65536,
            flatcake_enabled=True,
            flatcake_read_concurrency=concurrency,
        )
    )
    try:
        _store(adapter, keys)
        outputs = [Buffer(bytes(4096)) for _ in keys]
        task = adapter.submit_load_task(keys, cast("list[MemoryObj]", outputs))
        deadline = time.monotonic() + 5
        while (result := adapter.query_load_result(task)) is None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert result.popcount() == len(keys)
        assert [bytes(out.byte_array) for out in outputs] == [
            key.chunk_hash * 4096 for key in keys
        ]
        status = adapter.report_status()
        assert status["extent_buffered_read_bytes"] == 65536
        assert status["extent_buffered_read_runs"] == 8
    finally:
        adapter.close()


def test_parallel_extent_read_reuses_slot_before_slow_range_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = [ObjectKey(bytes([i]), "test", 0) for i in range(1, 9)]
    config = FSL2AdapterConfig.from_dict(
        {
            "base_path": str(tmp_path),
            "flatcake_extent_bytes": 32768,
            "flatcake_enabled": True,
            "flatcake_read_concurrency": 2,
        }
    )
    adapter = FSL2Adapter(config)
    slow_started = threading.Event()
    release_slow = threading.Event()
    later_started = threading.Event()
    preadv = os.preadv

    def read(fd: int, buffers: list[memoryview], offset: int) -> int:
        if offset == 0:
            slow_started.set()
            release_slow.wait(timeout=10)
        elif offset >= 16384:
            later_started.set()
        return preadv(fd, buffers, offset)

    try:
        _store(adapter, keys)
        monkeypatch.setattr(os, "preadv", read)
        selected = keys[::2]
        outputs = [Buffer(bytes(4096)) for _ in selected]
        task = adapter.submit_load_task(selected, cast("list[MemoryObj]", outputs))
        assert slow_started.wait(timeout=5)
        assert later_started.wait(timeout=2), "an available read slot stayed idle"
        assert adapter.query_load_result(task) is None
        release_slow.set()
        deadline = time.monotonic() + 5
        while (hits := adapter.query_load_result(task)) is None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert hits.get_indices_list() == list(range(len(selected)))
        assert [bytes(obj.byte_array) for obj in outputs] == [
            key.chunk_hash * 4096 for key in selected
        ]
    finally:
        release_slow.set()
        adapter.close()


def test_extent_round_trip_and_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = FSL2AdapterConfig.from_dict(
        {"base_path": str(tmp_path), "flatcake_extent_bytes": 65536}
    )
    adapter = FSL2Adapter(config)
    try:
        keys = [ObjectKey(bytes([i]), "test", 0) for i in range(4)]
        inputs = [Buffer(bytes([10 + i]) * 4096) for i in range(3)]
        task = adapter.submit_store_task(keys[:3], cast("list[MemoryObj]", inputs))
        deadline = time.monotonic() + 5
        stores = adapter.pop_completed_store_tasks()
        while task not in stores and time.monotonic() < deadline:
            time.sleep(0.01)
            stores = adapter.pop_completed_store_tasks()
        assert stores[task].is_successful()
        assert len(list(tmp_path.rglob("*.extent"))) == 1

        readahead_calls: list[tuple[int, int]] = []
        preadv = os.preadv

        def count_preadv(fd: int, buffers: list[memoryview], offset: int) -> int:
            readahead_calls.append((len(buffers), offset))
            return preadv(fd, buffers, offset)

        monkeypatch.setattr(os, "preadv", count_preadv)
        outputs = [Buffer(bytes(4096)) for _ in keys]
        load = adapter.submit_load_task(
            [keys[i] for i in (3, 2, 0, 1)], cast("list[MemoryObj]", outputs)
        )
        deadline = time.monotonic() + 5
        hits = adapter.query_load_result(load)
        while hits is None and time.monotonic() < deadline:
            time.sleep(0.01)
            hits = adapter.query_load_result(load)
        assert hits is not None
        assert hits.get_indices_list() == [1, 2, 3]
        assert readahead_calls == [(3, 0)]
        assert [o.byte_array for o in outputs] == [
            bytearray(4096),
            inputs[2].byte_array,
            inputs[0].byte_array,
            inputs[1].byte_array,
        ]
        adapter.delete(keys[1:2])
        assert len(list(tmp_path.rglob("*.extent"))) == 1
        assert adapter.get_usage().total_bytes_used == 8192
    finally:
        adapter.close()

    reopened = FSL2Adapter(config)
    try:
        assert reopened.get_usage().total_bytes_used == 8192
        lookup = reopened.submit_lookup_and_lock_task(keys, {})
        deadline = time.monotonic() + 5
        result = reopened.query_lookup_and_lock_result(lookup)
        while result is None and time.monotonic() < deadline:
            time.sleep(0.01)
            result = reopened.query_lookup_and_lock_result(lookup)
        assert result is not None
        assert result.get_indices_list() == [0, 2]
        reopened.delete([keys[0], keys[2]])
        assert not list(tmp_path.rglob("*.extent"))
        assert reopened.get_usage().total_bytes_used == 0
    finally:
        reopened.close()


def test_extent_snapshot_reuses_one_descriptor_per_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extents = FSExtents(tmp_path)
    keys = [ObjectKey(bytes([index]), "test", 0) for index in range(2)]
    extents.store(
        [(key, memoryview(bytes([index]) * 4096)) for index, key in enumerate(keys)],
        direct=False,
        max_bytes=8192,
    )
    real_open = os.open
    extent_opens: list[int] = []

    def observe_open(path, flags, *args):
        fd = real_open(path, flags, *args)
        if str(path).endswith(".extent"):
            extent_opens.append(flags)
        return fd

    try:
        monkeypatch.setattr(os, "open", observe_open)
        with extents.open_extent_snapshot(keys, use_odirect=False) as (locations, read):
            for location, value in zip(
                locations, (bytearray(4096), bytearray(4096)), strict=True
            ):
                assert location is not None
                assert read(location, [memoryview(value)], False) == 4096
        assert len(extent_opens) == 1
    finally:
        extents.close()
