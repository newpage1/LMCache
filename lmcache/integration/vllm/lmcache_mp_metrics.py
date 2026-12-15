# SPDX-License-Identifier: Apache-2.0
"""vLLM metrics for the LMCache MP connector."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import Any

# Third Party
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)

_LOOKUP_DURATION = "lookup_duration_seconds"
_READY_TO_SCHEDULE = "ready_to_schedule_seconds"


@dataclass
class LMCacheMPConnectorStats(KVConnectorStats):
    """Latency observations collected by the scheduler connector."""

    def __post_init__(self) -> None:
        self.data.setdefault(_LOOKUP_DURATION, [])
        self.data.setdefault(_READY_TO_SCHEDULE, [])

    def record_lookup(self, duration_seconds: float) -> None:
        self.data[_LOOKUP_DURATION].append(duration_seconds)

    def record_ready_to_schedule(self, duration_seconds: float) -> None:
        self.data[_READY_TO_SCHEDULE].append(duration_seconds)

    def clone_and_reset(self) -> "LMCacheMPConnectorStats":
        snapshot = LMCacheMPConnectorStats(
            data={
                _LOOKUP_DURATION: self.data[_LOOKUP_DURATION],
                _READY_TO_SCHEDULE: self.data[_READY_TO_SCHEDULE],
            }
        )
        self.reset()
        return snapshot

    def reset(self) -> None:
        self.data: dict[str, Any] = {
            _LOOKUP_DURATION: [],
            _READY_TO_SCHEDULE: [],
        }

    def aggregate(self, other: KVConnectorStats) -> KVConnectorStats:
        if not isinstance(other, LMCacheMPConnectorStats):
            raise TypeError(f"Cannot aggregate {type(other)}")
        self.data[_LOOKUP_DURATION].extend(other.data[_LOOKUP_DURATION])
        self.data[_READY_TO_SCHEDULE].extend(other.data.get(_READY_TO_SCHEDULE, ()))
        return self

    def reduce(self) -> dict[str, int | float]:
        durations = self.data[_LOOKUP_DURATION]
        ready_durations = self.data[_READY_TO_SCHEDULE]
        if not durations and not ready_durations:
            return {}
        result: dict[str, int | float] = {}
        if durations:
            result.update(
                {
                    "LMCache MP lookup count": len(durations),
                    "LMCache MP lookup avg latency (ms)": round(
                        sum(durations) / len(durations) * 1000, 3
                    ),
                }
            )
        if ready_durations:
            result.update(
                {
                    "LMCache MP ready-to-schedule count": len(ready_durations),
                    "LMCache MP ready-to-schedule avg latency (ms)": round(
                        sum(ready_durations) / len(ready_durations) * 1000, 3
                    ),
                }
            )
        return result

    def is_empty(self) -> bool:
        return not self.data[_LOOKUP_DURATION] and not self.data[_READY_TO_SCHEDULE]


class LMCacheMPPromMetrics(KVConnectorPromMetrics):
    """Expose LMCache MP scheduler latencies through vLLM Prometheus metrics."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        ready_histogram = self._histogram_cls(
            name="vllm:lmcache_mp_ready_to_schedule_duration_seconds",
            documentation=(
                "Time from receipt of a completed LMCache MP load to building "
                "connector metadata for the request's first scheduled prefill."
            ),
            labelnames=labelnames,
        )
        self._ready_to_schedule = {
            engine_idx: ready_histogram.labels(*labelvalues)
            for engine_idx, labelvalues in per_engine_labelvalues.items()
        }
        histogram = self._histogram_cls(
            name="vllm:lmcache_mp_lookup_duration_seconds",
            documentation="LMCache MP lookup latency observed by vLLM.",
            labelnames=labelnames,
        )
        self._lookup_duration = {
            engine_idx: histogram.labels(*labelvalues)
            for engine_idx, labelvalues in per_engine_labelvalues.items()
        }

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        for duration in transfer_stats_data.get(_LOOKUP_DURATION, []):
            self._lookup_duration[engine_idx].observe(duration)
        for duration in transfer_stats_data.get(_READY_TO_SCHEDULE, []):
            self._ready_to_schedule[engine_idx].observe(duration)
