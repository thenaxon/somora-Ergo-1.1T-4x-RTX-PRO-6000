"""Opt-in route diagnostics for an eager Ergo TP worker."""

from __future__ import annotations

import atexit
import json
import logging
import os
from multiprocessing.util import Finalize
from pathlib import Path
import re
import threading
import time
from uuid import uuid4

LOG = logging.getLogger(__name__)
DEFAULT_PATH = "/cache/route-stats"
DECODE_MAX_ROWS = 64
DUMP_INTERVAL_S = 60
_COLLECTOR = None


def accumulate(torch, ids, hits, touches) -> None:
    """Count valid route slots and distinct experts without extracting scalars."""
    flat = ids.reshape(-1).long()
    valid = (flat >= 0) & (flat < hits.numel())
    counts = torch.zeros_like(hits)
    counts.scatter_add_(0, flat.clamp(0, hits.numel() - 1), valid.long())
    hits.add_(counts)
    touches.add_(counts > 0)


class RouteStats:
    def __init__(self, path: Path, profile: str, interval_s: float = DUMP_INTERVAL_S) -> None:
        self.path = path
        self.profile = profile
        self.interval_s = interval_s
        self.path.mkdir(parents=True, exist_ok=True)
        self.session = uuid4().hex
        self.epoch = 0
        self.sequence = 0
        self.counters = {}
        self.stream = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, name="ergo-route-stats", daemon=True)
        self.thread.start()

    def wrap(self, route, layer: str, experts: int):
        def counted(x):
            weights, ids = route(x)
            self.record(layer, experts, ids)
            return weights, ids

        return counted

    def record(self, layer: str, experts: int, ids) -> None:
        import torch

        if ids.numel() == 0:
            return
        phase = "decode" if ids.shape[0] <= DECODE_MAX_ROWS else "prefill"
        key = (phase, layer)
        stream = torch.cuda.current_stream(ids.device) if ids.is_cuda else None
        if ids.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Route statistics require eager execution")
        with self.lock:
            if self.stream is not None and stream != self.stream:
                stream.wait_stream(self.stream)
            self.stream = stream
            if key not in self.counters:
                self.counters[key] = torch.zeros((3, experts), dtype=torch.int64, device=ids.device)
            counts = self.counters[key]
            accumulate(torch, ids, counts[0], counts[1])
            counts[2, 0].add_(1)

    def snapshot(self, reason: str, *, label: str | None = None, reset: bool = False) -> Path:
        # Only the dump thread waits for device work. The lock prevents a route
        # update from crossing the snapshot/reset boundary on another stream.
        with self.lock:
            if self.stream is not None:
                self.stream.synchronize()
            phases = {}
            for (phase, layer), counts in sorted(self.counters.items()):
                hits, touches, calls = counts.tolist()
                phases.setdefault(phase, {})[layer] = {"calls": calls[0], "hits": hits, "touches": touches}
            record = {
                "schema_version": 1,
                "session": self.session,
                "epoch": self.epoch,
                "sequence": self.sequence,
                "unix_time": time.time(),
                "profile": self.profile,
                "tp_rank": 0,
                "decode_max_rows": DECODE_MAX_ROWS,
                "reason": reason,
                "phases": phases,
            }
            name = label or f"{self.session}-{self.sequence:06d}-{reason}"
            target = self.path / f"{name}.json"
            if target.exists():
                raise FileExistsError(target)
            pending = self.path / f".{self.session}.tmp"
            pending.write_text(json.dumps(record) + "\n", encoding="utf-8")
            pending.replace(target)
            self.sequence += 1
            if reset:
                self.epoch += 1
                self.counters.clear()
                self.stream = None
            return target

    def _poll(self) -> None:
        control = self.path / "control"
        pending_control = self.path / f".{self.session}.control"
        next_dump = time.monotonic() + self.interval_s
        while not self.stop.wait(0.5):
            try:
                control.replace(pending_control)
            except FileNotFoundError:
                pass
            except OSError:
                LOG.exception("Cannot read route statistics control in %s", self.path)
            else:
                try:
                    parts = pending_control.read_text(encoding="utf-8").split()
                    if (len(parts) != 2 or parts[0] not in ("dump", "dump-reset")
                            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", parts[1])):
                        raise ValueError("Expected 'dump LABEL' or 'dump-reset LABEL'")
                    self.snapshot(parts[0], label=parts[1], reset=parts[0] == "dump-reset")
                except Exception:
                    LOG.exception("Route statistics control command failed")
                finally:
                    pending_control.unlink(missing_ok=True)
            now = time.monotonic()
            if now >= next_dump:
                try:
                    self.snapshot("periodic")
                except Exception:
                    LOG.exception("Periodic route statistics dump failed")
                next_dump = now + self.interval_s

    def close(self) -> None:
        if self.stop.is_set():
            return
        self.stop.set()
        self.thread.join()
        try:
            self.snapshot("shutdown")
        except Exception:
            LOG.exception("Final route statistics dump failed")


def instrument_route(model_config, tp_rank: int, layer: str, experts: int, route):
    global _COLLECTOR
    if not model_config.enforce_eager:
        raise ValueError("SPARK_ERGO_ROUTE_STATS requires --enforce-eager to cover every request")
    # TP workers see identical hidden states after TP collectives. The gate
    # and bias are replicated, and routing precedes any expert/rank filtering.
    if tp_rank != 0:
        return route
    if _COLLECTOR is None:
        _COLLECTOR = RouteStats(
            Path(os.environ.get("SPARK_ERGO_ROUTE_STATS_PATH", DEFAULT_PATH)),
            os.environ.get("SPARK_ERGO_PROFILE", "unspecified"),
        )
        atexit.register(_COLLECTOR.close)
        Finalize(None, _COLLECTOR.close, exitpriority=30)
    return _COLLECTOR.wrap(route, layer, experts)
