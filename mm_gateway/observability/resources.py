"""Per-gateway activity for the management console.

Updates happen on the gateway event loop. Each operation touches a few
independent aggregates, never the cross product of key, backend, model, etc.
A generation observation stays open until the supervisor settles the task.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable

from mm_gateway.core.exceptions import GatewayError

# Kind, public identifier, parent (account owner or model modality).
Resource = tuple[str, str, str]


@dataclass
class _Stats:
    in_flight: int = 0
    succeeded: int = 0
    failed: int = 0
    rejected: int = 0
    duration: float = 0.0
    spent: float = 0.0
    last_seen: float | None = None

    def snapshot(self, resource: Resource) -> dict:
        kind, name, parent = resource
        finished = self.succeeded + self.failed
        return {
            "kind": kind, "name": name, "parent": parent or None,
            "requests": finished + self.in_flight + self.rejected,
            "in_flight": self.in_flight, "succeeded": self.succeeded,
            "failed": self.failed, "rejected": self.rejected,
            "mean_duration_s": self.duration / finished if finished else None,
            "spent_usd": round(self.spent, 6), "last_seen": self.last_seen,
        }


class Observation:
    def __init__(self, entries: list[_Stats]):
        self.entries = entries
        self.started = time.monotonic()
        self.admitted = False
        for entry in entries:
            entry.in_flight += 1
            entry.last_seen = time.time()

    def finish(self, success: bool, *, rejected: bool = False, cost: float | None = None) -> None:
        duration = time.monotonic() - self.started
        for entry in self.entries:
            entry.in_flight -= 1
            entry.last_seen = time.time()
            if rejected:
                entry.rejected += 1
                continue
            if success:
                entry.succeeded += 1
            else:
                entry.failed += 1
            entry.duration += duration
            entry.spent += cost or 0.0
        self.entries = []

    def __enter__(self) -> Observation:
        return self

    def __exit__(self, exc_type, exc, _tb) -> None:
        # Normal completion may be deferred to a task monitor. Exceptions
        # before then (including cancellation) must not leak in-flight work.
        if exc_type is not None:
            # Upstream 4xx responses after admission (e.g. a provider 429)
            # are failed attempts, distinct from gateway refusals.
            rejected = not self.admitted and isinstance(exc, GatewayError) and 400 <= exc.status_code < 500
            self.finish(False, rejected=rejected)


class ResourceActivity:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._entries: dict[Resource, _Stats] = {}

    def start(self, *resources: Resource) -> Observation:
        return Observation([self._entries.setdefault(r, _Stats()) for r in resources] if self.enabled else [])

    def record(self, resource: Resource, success: bool, duration: float) -> None:
        """A completed HTTP route, proxy account attempt or plugin hook."""
        if not self.enabled:
            return
        entry = self._entries.setdefault(resource, _Stats())
        entry.succeeded += int(success)
        entry.failed += int(not success)
        entry.last_seen = time.time()
        entry.duration += duration

    def snapshot(self, configured: Iterable[Resource]) -> list[dict]:
        if not self.enabled:
            return []
        # Include idle resources, and retain activity since startup across edits.
        resources = self._entries.keys() | set(configured)
        return [self._entries.get(r, _Stats()).snapshot(r) for r in sorted(resources)]
