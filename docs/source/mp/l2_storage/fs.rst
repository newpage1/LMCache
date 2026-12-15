FileSystem
==========

A pure file-system L2 adapter using async I/O (``aiofiles``).  Each KV cache
object is stored as a raw ``.data`` file whose name encodes the full
``ObjectKey``.  Does **not** require NIXL -- works on any POSIX file system.

**Required fields:**

- ``base_path``: Directory for storing KV cache files.

**Optional fields:**

- ``relative_tmp_dir``: Relative sub-directory for temporary files during
  writes (atomic rename on completion).
- ``read_ahead_size``: Trigger file-system read-ahead by reading this many
  bytes first (positive integer, optional).
- ``use_odirect``: ``true`` or ``false`` (default ``false``) -- bypass the
  page cache via ``O_DIRECT``.
- ``flatcake_enabled``: ``true`` or ``false`` (default ``false``) -- enable
  bounded concurrent reads for object files and packed extents.
- ``flatcake_read_concurrency``: positive read concurrency when the feature
  is enabled (default ``1``). In extent mode, adjacent ranges are coalesced
  and can be split at destination buffer boundaries for parallel reads.
- ``flatcake_extent_bytes``: target maximum bytes per packed extent. ``0``
  selects the original file layout. Extent mode is private to one server
  process and reads existing per-object files alongside extent files.
- ``flatcake_session_extents``: ``true`` or ``false`` (default ``false``).
  In extent mode, stores carrying ``lmcache.session_id`` in request
  ``kv_transfer_params`` append to a scoped file until its byte limit.
  Stores without a valid hint use batch-local extents. Reads use the object
  key and can omit the hint.
- ``flatcake_preallocate``: ``true`` or ``false`` (default ``false``).
  Requires session extents. New scoped files reserve their configured byte
  limit with ``posix_fallocate`` on supported filesystems. The sidecar records
  the logical append offset separately. Reserved space counts against the
  filesystem's free space, including bytes that do not yet hold KV data.
- ``flatcake_layer_major``: ``true`` or ``false`` (default ``false``).
  Requires extent mode. Supported homogeneous KV tensors are written with
  each layer and K/V plane contiguous across the batch. Full-object reads
  scatter the ranges back into the original layout. Unsupported layouts stay
  in the object format. Keep extent mode enabled to read these files after
  disabling layer-major writes.

**Configuration examples:**

.. code-block:: bash

    # Basic FS adapter
    --l2-adapter '{"type": "fs", "base_path": "/data/lmcache/l2"}'

    # With temp directory
    --l2-adapter '{"type": "fs", "base_path": "/data/lmcache/l2", "relative_tmp_dir": ".tmp"}'

    # With O_DIRECT for bypassing page cache
    --l2-adapter '{"type": "fs", "base_path": "/data/lmcache/l2", "use_odirect": true}'

    # Bounded concurrent SSD reads
    --l2-adapter '{"type": "fs", "base_path": "/data/lmcache/l2", "use_odirect": true, "flatcake_enabled": true, "flatcake_read_concurrency": 8}'

    # Pack new objects into private extents and read adjacent ranges together
    --l2-adapter '{"type": "fs", "base_path": "/data/lmcache/l2", "use_odirect": true, "flatcake_extent_bytes": 134217728}'

    # Reuse space in a session's extent across store batches
    --l2-adapter '{"type": "fs", "base_path": "/data/lmcache/l2", "use_odirect": true, "flatcake_extent_bytes": 671088640, "flatcake_session_extents": true}'
