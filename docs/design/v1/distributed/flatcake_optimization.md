# FlatCake-inspired DDR and SSD optimizations

## Scope

The FlatCake paper describes workload-aware placement, session-local SSD
segments, layer-major recovery, and a scheduler that keeps all-DDR requests
ahead of requests that require SSD recovery. LMCache MP already separates DDR
L1 managers, L2 adapters, and the prefetch controller. The first implementation
uses those existing boundaries.

## DDR path

`--l1-prefetch-fast-path` probes the configured L1 managers before submitting a
request to the L2 prefetch queue. A complete hit is completed on the caller's
thread. A partial hit releases the probe locks and uses the regular L2 plan.
The default is disabled. The partial-hit rule is required because a probe must
not hold read locks while waiting for L2 admission.

## SSD path

The filesystem L2 adapter accepts `flatcake_enabled` and
`flatcake_read_concurrency` for bounded concurrent reads of individual files
and extents. The enabled extent reader splits large contiguous ranges at
destination-buffer boundaries and shares the per-adapter I/O concurrency
limit with the individual-file path. Each object is marked complete only
after every expected range has been read.
`flatcake_extent_bytes` independently enables packing a store batch into a
private extent. Each extent has a sidecar recording each full object key,
offset, and size. The adapter publishes that index after writing the payload
and recovers published entries on restart. Adjacent load ranges share a
`preadv` call and retain their original result bitmap positions. Deleting a
key preserves the offsets of live keys. Deleting the last key frees the file.
The adapter can still read preexisting individual files in extent mode.

`flatcake_layer_major` selects layer-first writes for homogeneous tensor
batches with one layout of shape `[KV, layers, slots, hidden]` or
`[layers, slots, hidden]`. A segment stores each layer's planes, with
the same plane of all objects adjacent. Its index carries the first
offset, plane and layer counts, stride, and object byte length. Unmatched
layouts retain the contiguous object format. Full-object loading scatters
the on-disk ranges back into the original tensor layout. Changing this switch
does not alter the read format of existing entries.

A layer read uses the existing FS load task and completion bitmap. The
caller supplies a zero-based first layer, an optional count of consecutive
layers, and one compact, writable buffer per key. A two-plane destination
holds all requested K layers followed by all requested V layers. Any missing
range makes the object a miss for that task. The caller retains its buffers
until completion and may reuse them after the dependent transfer completes.

`flatcake_session_extents` groups appends by the request's
`lmcache.session_id`, model, rank, object group, cache salt, and identity tags.
The scope selects the extent. The object key controls reuse. The adapter
recovers the scope from the sidecar after a restart. A full extent rolls over
to a new file. An unhinted store uses a batch-local extent.
`flatcake_preallocate` optionally reserves a scoped extent's configured
capacity with `posix_fallocate`. Sidecars retain the logical append end,
which keeps reserved zeroes out of lookup and load results. The default is
disabled because the b02 run reduced performance despite reducing the median
filesystem extent count from 12 to 1.

The `placement_hint` store policy accepts `lmcache.storage_tier` values of
`ddr` or `ssd` through request `kv_transfer_params`. DDR hints keep writes in
L1. SSD hints drop the DDR copy after an acknowledged L2 store. The hint is
advisory and does not participate in object identity. Pair it with the
`skip_l1` prefetch policy to release SSD reads after use.

The `placement_hint` prefetch policy is a capacity-aware option. It retains
DDR-tagged and untagged loads, and makes SSD-tagged loads temporary. With
enough DDR, the regular `default` policy can retain all successful SSD loads
and is faster for repeated replay. With insufficient DDR, retention changes
the L1/L2 hit split and must be evaluated with the hit-token coverage check.

## Validation

Unit tests cover complete DDR hits, partial DDR plus L2 hits, O_DIRECT reads,
missing SSD objects, short reads, and the enabled SSD batch path. The b02
benchmark runs the same Qwen3-0.6B streaming workload with the switch disabled
and enabled. It records TTFT, p95 TTFT, output TPS, L1/L2 hit tokens, output
hashes, and the intended storage tier. A performance claim requires the target
tier hit coverage and matching output hashes in both runs.

## Follow-up

The filesystem adapter's `read_runs` and `read_bytes` count merged load
ranges and payload bytes. A range may issue several vector I/O calls because
the OS limits the number of buffers in each call. Measuring physical read
amplification requires device counters under a controlled workload.

For a regular full-object load, extent mode pins one buffered descriptor and,
when usable, one O_DIRECT descriptor per extent file for the lifetime of the
load task. The load keeps the same inode while deletion publishes a replacement
and closes every descriptor before the task can be reclaimed. The status fields
`extent_direct_read_bytes` and `extent_buffered_read_bytes` report the returned
payload bytes by actual path. They include direct-I/O fallback bytes and do not
claim to be device-level physical counters.

The `default` prefetch policy retains successful SSD loads in DDR, while
`skip_l1` deletes the temporary copy after the request. A workload that replays
the same prefixes can therefore measure the two-stage SSD-to-DDR path. The
retaining policy requires enough DDR for the working set. With insufficient DDR,
eviction changes the hit distribution and the result is not comparable to a
fully retained run.

The current MP connector submits a whole-request retrieve and has a no-op
`wait_for_layer_load`. A layer-ready implementation must use the indexed
layer ranges, stage a bounded number of layers, record copy-stream events,
and make vLLM's attention gate consume those events.

The b02 data-plane smoke reads one 28-layer, two-plane session through the
layer load task, alternates two host staging windows, records one NPU event
per layer, and checks the assembled NPU buffer against whole-object restore.
With 128 query tokens, the whole-prefix gate takes 440.23 ms on average for
37 SSD objects and 246.29 ms for 37 DDR objects. The layer gate takes 435.43
and 256.06 ms respectively. Seven of eight layer groups finish attention
before the final KV group, and all outputs match. Host packing is 214.8 ms
for SSD and 231.4 ms for DDR, while H2D is about 33 ms and scatter is about
2.6 ms. The layer gate therefore exposes overlap in the data plane but does
not yet improve the DDR path. O_DIRECT cannot consume the pinned host buffer
on this 910B3 deployment, so the smoke uses ordinary DDR for direct reads and
pinned DDR for the asynchronous NPU copy.

In the b02 layout-only A/B, both arms served 24 identical requests with
113,664 SSD hit tokens. The enabled arm stored all 333 objects in 28-layer,
two-plane layout. With the host's vector I/O limit, mean TTFT changed from
683.00 to 752.33 ms and output TPS from 35.43 to 34.63. Both arms use the
whole-request retrieve barrier.
