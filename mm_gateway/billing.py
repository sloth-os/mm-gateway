"""The cost ledger: spend, reservations and budgets (docs/design/auto-mode.md#budgets-and-the-ledger).

Auto mode estimates a task's cost before calling a provider and **holds** that
amount against every applicable budget; the hold becomes a **reservation** once
the provider accepts the task, and the background monitor **settles** it when
the task finishes (succeeded: actual cost — provider-reported, else the estimate
— moves to spent; failed/cancelled/expired: released at no cost). Holding before
the call makes concurrent creates safe: ten parallel requests cannot all see the
same remaining budget.

Budgets: a key's operator budget (``keys[].budget``, per UTC day, month or
total) and client scopes (``routing.budget.scope``, lifetime totals, capped by
the client's ``limit_usd`` and the operator's ``scopes_limit_usd``).

Admissions and settlements can be persisted for a single worker. A multi-instance
deployment injects a shared implementation via ``create_app(..., ledger=...)``.
"""

from __future__ import annotations

import itertools
import math
import sqlite3
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from mm_gateway.config import KeyConfig
from mm_gateway.core.exceptions import ExpiredKeyError, GatewayError, RequestLimitError
from mm_gateway.observability.logging import get_logger
from mm_gateway.observability.metrics import STORE as METRICS, prometheus_labels
from mm_gateway.usage_store import UsageStore

log = get_logger("ledger")

_EPS = 1e-9


def utc_now() -> datetime:
    return datetime.now(UTC)


def period_window(kind: str, now: datetime) -> tuple[str, datetime | None, datetime | None]:
    """``(period id, start, end)`` of the budget period containing ``now`` (UTC)."""
    if kind == "day":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return start.strftime("%Y-%m-%d"), start, start + timedelta(days=1)
    if kind == "month":
        start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        end = start.replace(year=start.year + 1, month=1) if start.month == 12 \
            else start.replace(month=start.month + 1)
        return start.strftime("%Y-%m"), start, end
    return "total", None, None


@dataclass
class _Hold:
    key_id: str
    day: str
    scope: str | None
    model: str
    modality: str
    amount: float
    priced: bool = True
    task: tuple[str, str, str] | None = None
    # A video's billing rates at its size: settlement prices the seconds the task reports with them
    rates: dict[str, float] | None = None


@dataclass
class BudgetRejection:
    """Why a hold was refused (the binding budget and its state)."""

    budget: str  # "key" | "total" | "scope"
    scope: str | None
    limit_usd: float
    spent_usd: float
    reserved_usd: float
    estimate_usd: float

    def to_dict(self) -> dict:
        return {
            "budget": self.budget,
            "scope": self.scope,
            "limit_usd": round(self.limit_usd, 6),
            "spent_usd": round(self.spent_usd, 6),
            "reserved_usd": round(self.reserved_usd, 6),
            "remaining_usd": round(max(0.0, self.limit_usd - self.spent_usd - self.reserved_usd), 6),
            "estimated_cost": round(self.estimate_usd, 6),
        }


@dataclass
class CostLedger:
    """Thread-safe admission and spend ledger keyed by API key ID."""

    clock: Callable[[], datetime] = utc_now
    timer: Callable[[], float] = time.monotonic
    store: UsageStore | None = None
    _requests: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _recent: dict[str, deque[float]] = field(default_factory=lambda: defaultdict(deque))
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _ids: itertools.count = field(default_factory=lambda: itertools.count(1))
    _holds: dict[int, _Hold] = field(default_factory=dict)
    _by_task: dict[tuple[str, str, str], int] = field(default_factory=dict)
    _key_spent: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    _key_tasks: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    _scope_spent: dict[tuple[str, str], float] = field(default_factory=lambda: defaultdict(float))
    _scope_tasks: dict[tuple[str, str], int] = field(default_factory=lambda: defaultdict(int))
    _model_spent: dict[tuple[str, str], dict[tuple[str, str], list]] = field(
        default_factory=lambda: defaultdict(dict)
    )
    _scope_limits: dict[tuple[str, str], float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.store is None:
            return
        self._requests.update(self.store.requests())
        for row in self.store.spend():
            self._add_spend(*row)
        for key_id, scope, amount, tasks, limit in self.store.scopes():
            self._scope_spent[key_id, scope] = amount
            self._scope_tasks[key_id, scope] = tasks
            if limit is not None:
                self._scope_limits[key_id, scope] = limit

    def _add_spend(self, key_id: str, day: str, model: str, modality: str, amount: float, tasks: int) -> None:
        # A later change of budget period must not reset spend. The admission
        # date determines which calendar periods own the task, even across UTC midnight.
        for period in (day, day[:7], "total"):
            self._key_spent[key_id, period] += amount
            self._key_tasks[key_id, period] += tasks
            entry = self._model_spent[key_id, period].setdefault((model, modality), [0.0, 0])
            entry[0] += amount
            entry[1] += tasks

    # -- request limits ------------------------------------------------------ #

    def _window(self, key_id: str, now: float) -> deque[float]:
        recent = self._recent[key_id]
        while recent and recent[0] <= now - 60:
            recent.popleft()
        return recent

    @staticmethod
    def _retry_after(recent: deque[float], rpm: int, now: float) -> int:
        # A limit lowered live can be below the number already admitted.
        return max(1, math.ceil(recent[-rpm] + 60 - now))

    def _admit(self, key: KeyConfig) -> None:
        # A request can wait for an idempotency lock or a plugin after auth.
        if key.expired:
            raise ExpiredKeyError()
        used = self._requests[key.id]
        limit, rpm = key.total_request_limit, key.rate_limit_rpm
        now = self.timer()
        recent = self._window(key.id, now)
        if limit is not None and used >= limit:
            METRICS.inc_counter("gateway_request_rejections_total", key=key.id, reason="total")
            raise RequestLimitError(limit, used)
        if rpm is not None and len(recent) >= rpm:
            METRICS.inc_counter("gateway_request_rejections_total", key=key.id, reason="rate")
            raise RequestLimitError(rpm, len(recent), retry_after=self._retry_after(recent, rpm, now))
        if self.store is not None:
            try:
                self.store.admit(key.id)
            except sqlite3.Error as exc:
                log.error("usage_store_error", operation="admit", error=str(exc))
                METRICS.inc_counter("gateway_usage_store_errors_total", operation="admit")
                raise GatewayError("Could not record key usage.", code="usage_store_error", status_code=503) from exc
        self._requests[key.id] += 1
        recent.append(now)

    def admit_proxy(self, key: KeyConfig) -> None:
        """An authorized HTTP forward or WebSocket handshake consumes one request."""
        with self._lock:
            self._admit(key)

    def _request_usage(self, key: KeyConfig | None, key_id: str) -> dict:
        used = self._requests.get(key_id, 0)
        limit = key.total_request_limit if key else None
        rpm = key.rate_limit_rpm if key else None
        now = self.timer()
        recent = self._window(key_id, now)
        return {
            "used": used, "limit": limit,
            "remaining": max(0, limit - used) if limit is not None else None,
            "last_minute": len(recent), "rate_limit_rpm": rpm,
            "rate_remaining": max(0, rpm - len(recent)) if rpm is not None else None,
            "retry_after_seconds": self._retry_after(recent, rpm, now) if rpm and len(recent) >= rpm else None,
        }

    # -- budgets ------------------------------------------------------------- #

    @staticmethod
    def total_limit(key: KeyConfig | None) -> float | None:
        if key is None:
            return None
        legacy = key.budget.limit_usd if key.budget and key.budget.period == "total" else None
        return min((v for v in (legacy, key.total_cost_limit_usd) if v is not None), default=None)

    @staticmethod
    def key_limit(key: KeyConfig | None) -> float | None:
        if key and key.budget and key.budget.period != "total" and key.budget.limit_usd is not None:
            return key.budget.limit_usd
        return CostLedger.total_limit(key)

    @staticmethod
    def scope_limit(key: KeyConfig | None, client_limit: float | None) -> float | None:
        operator = key.budget.scopes_limit_usd if key is not None and key.budget is not None else None
        limits = [v for v in (client_limit, operator) if v is not None]
        return min(limits) if limits else None

    def applies(self, key: KeyConfig | None, scope: str | None, client_limit: float | None) -> bool:
        """True iff any cap constrains a task of ``key`` in ``scope``."""
        if self.key_limit(key) is not None:
            return True
        return scope is not None and self.scope_limit(key, client_limit) is not None

    @staticmethod
    def _kind(key: KeyConfig | None) -> str:
        if key and key.total_cost_limit_usd is not None and (not key.budget or key.budget.limit_usd is None):
            return "total"
        return key.budget.period if key and key.budget else "month"

    def _reserved(self, key_id: str, *, period: str | None = None, scope: str | None = None) -> float:
        total = 0.0
        for hold in self._holds.values():
            if hold.key_id != key_id:
                continue
            if period and period != "total" and not hold.day.startswith(period):
                continue
            if scope is not None and hold.scope != scope:
                continue
            total += hold.amount
        return total

    def _check(self, key: KeyConfig | None, scope: str | None, client_limit: float | None,
               amount: float, now: datetime) -> BudgetRejection | None:
        key_id = key.id if key is not None else "anonymous"
        period = period_window(self._kind(key), now)[0]
        budgets = [("key", period, self.key_limit(key))]
        if period != "total":
            budgets.append(("total", "total", self.total_limit(key)))
        for name, period, limit in budgets:
            if limit is None:
                continue
            spent = self._key_spent[(key_id, period)]
            reserved = self._reserved(key_id, period=period)
            if spent + reserved + amount > limit + _EPS:
                return BudgetRejection(name, None, limit, spent, reserved, amount)
        if scope is not None:
            slimit = self.scope_limit(key, client_limit)
            if slimit is not None:
                spent = self._scope_spent[(key_id, scope)]
                reserved = self._reserved(key_id, scope=scope)
                if spent + reserved + amount > slimit + _EPS:
                    return BudgetRejection("scope", scope, slimit, spent, reserved, amount)
        return None

    def check(self, key: KeyConfig | None, scope: str | None, client_limit: float | None,
              amount: float) -> BudgetRejection | None:
        """Would a task costing ``amount`` fit every applicable budget right now?"""
        with self._lock:
            return self._check(key, scope, client_limit, amount, self.clock())

    # -- holds, reservations, settlement ------------------------------------- #

    def hold(self, key: KeyConfig | None, *, scope: str | None, client_limit: float | None,
             model: str, modality: str, amount: float | None,
             rates: dict[str, float] | None = None, count_request: bool = False) -> int | BudgetRejection:
        """Atomically check and hold ``amount`` (``None`` = unpriced, holds 0)."""
        key_id = key.id if key is not None else "anonymous"
        value = max(0.0, amount or 0.0)
        with self._lock:
            now = self.clock()
            rejection = self._check(key, scope, client_limit, value, now)
            if rejection is not None:
                return rejection
            if count_request and key is not None:
                self._admit(key)
            hold_id = next(self._ids)
            self._holds[hold_id] = _Hold(key_id=key_id, day=now.date().isoformat(), scope=scope,
                                         model=model, modality=modality, amount=value,
                                         priced=amount is not None, rates=rates)
            if scope is not None:
                limit = self.scope_limit(key, client_limit)
                if limit is not None:
                    self._scope_limits[(key_id, scope)] = limit
            return hold_id

    def bind(self, hold_id: int, *, modality: str, backend: str, task_id: str) -> None:
        """The provider accepted the task: the hold becomes its reservation."""
        token = (modality, backend, task_id)
        with self._lock:
            hold = self._holds.get(hold_id)
            if hold is None:
                return
            hold.task = token
            self._by_task[token] = hold_id

    def release(self, hold_id: int) -> None:
        with self._lock:
            hold = self._holds.pop(hold_id, None)
            if hold is not None and hold.task is not None:
                self._by_task.pop(hold.task, None)

    def settle(self, *, modality: str, backend: str, task_id: str,
               cost: float | None, source: str) -> float | None:
        """Finish a task's reservation: record ``cost`` as spent, or release it (``None``)."""
        token = (modality, backend, task_id)
        with self._lock:
            hold_id = self._by_task.pop(token, None)
            hold = self._holds.pop(hold_id, None) if hold_id is not None else None
            if hold is None:
                return None
            if cost is None:
                return None
            amount = max(0.0, cost)
            self._add_spend(hold.key_id, hold.day, hold.model, hold.modality, amount, 1)
            if hold.scope is not None:
                self._scope_spent[(hold.key_id, hold.scope)] += amount
                self._scope_tasks[(hold.key_id, hold.scope)] += 1
            if self.store is not None:
                try:
                    self.store.settle(hold.key_id, hold.day, hold.model, hold.modality, amount,
                                      hold.scope, self._scope_limits.get((hold.key_id, hold.scope)))
                except sqlite3.Error as exc:
                    # Already counted in memory. The store retries before the next admission.
                    log.error("usage_store_error", operation="settle", error=str(exc))
                    METRICS.inc_counter("gateway_usage_store_errors_total", operation="settle")
        METRICS.inc_counter("gateway_cost_usd_total", amount, key=hold.key_id,
                            modality=hold.modality, model=hold.model, source=source)
        log.info("ledger_settled", task_id=task_id, backend=backend, modality=modality,
                 model=hold.model, cost=round(amount, 6), source=source, scope=hold.scope)
        return amount

    def rates(self, *, modality: str, backend: str, task_id: str) -> dict[str, float] | None:
        """The billing rates a task's reservation was made at, or ``None``."""
        with self._lock:
            hold_id = self._by_task.get((modality, backend, task_id))
            hold = self._holds.get(hold_id) if hold_id is not None else None
            return dict(hold.rates) if hold is not None and hold.rates else None

    def reservation(self, *, modality: str, backend: str, task_id: str) -> tuple[float, bool] | None:
        """``(reserved amount, priced)`` of a task's reservation, or ``None``."""
        with self._lock:
            hold_id = self._by_task.get((modality, backend, task_id))
            hold = self._holds.get(hold_id) if hold_id is not None else None
            return (hold.amount, hold.priced) if hold is not None else None

    # -- reporting ------------------------------------------------------------ #

    def _key_state(self, key_id: str, period: str, limit: float | None) -> dict:
        spent = self._key_spent.get((key_id, period), 0.0)
        reserved = self._reserved(key_id, period=period)
        return {
            "limit_usd": limit,
            "spent_usd": round(spent, 6),
            "reserved_usd": round(reserved, 6),
            "remaining_usd": None if limit is None else round(max(0.0, limit - spent - reserved), 6),
            "tasks": self._key_tasks.get((key_id, period), 0),
        }

    def key_state(self, key: KeyConfig | None) -> dict:
        """Budget for routing responses, without scanning scope or model history."""
        key_id = key.id if key else "anonymous"
        with self._lock:
            period = period_window(self._kind(key), self.clock())[0]
            return self._key_state(key_id, period, self.key_limit(key))

    def scope_state(self, key: KeyConfig | None, scope: str, client_limit: float | None = None) -> dict:
        key_id = key.id if key is not None else "anonymous"
        with self._lock:
            limit = self.scope_limit(key, client_limit)
            if limit is None:
                limit = self._scope_limits.get((key_id, scope))
            spent = self._scope_spent.get((key_id, scope), 0.0)
            reserved = self._reserved(key_id, scope=scope)
            return {
                "scope": scope,
                "limit_usd": limit,
                "spent_usd": round(spent, 6),
                "reserved_usd": round(reserved, 6),
                "remaining_usd": None if limit is None else round(max(0.0, limit - spent - reserved), 6),
                "tasks": self._scope_tasks.get((key_id, scope), 0),
            }

    def usage(self, key: KeyConfig | None, scope: str | None = None) -> dict:
        """The ``GET /v1/usage`` body for ``key``."""
        key_id = key.id if key is not None else "anonymous"
        kind = self._kind(key)
        period, start, end = period_window(kind, self.clock())
        with self._lock:
            current = self._key_state(key_id, period, self.key_limit(key))
            total = self._key_state(key_id, "total", self.total_limit(key))
            requests = self._request_usage(key, key_id)
            scopes = sorted({s for (k, s) in self._scope_spent if k == key_id}
                            | {h.scope for h in self._holds.values() if h.key_id == key_id and h.scope}
                            | {s for (k, s) in self._scope_limits if k == key_id})
            models = [
                {"model": model, "modality": modality, "spent_usd": round(v[0], 6), "tasks": v[1]}
                for (model, modality), v in self._model_spent.get((key_id, period), {}).items()
            ]
        if scope is not None:
            scopes = [scope]
        return {
            "object": "usage",
            "currency": "USD",
            "period": {"kind": kind, "start": start, "end": end},
            "expires_at": key.expires_at if key else None,
            "expired": key.expired if key else False,
            "key": current,
            "total": total,
            "requests": requests,
            "scopes": [self.scope_state(key, s) for s in scopes],
            "models": sorted(models, key=lambda m: (-m["spent_usd"], m["model"])),
        }

    def render_prometheus(self, keys: list[KeyConfig]) -> str:
        """Spend and admission gauges. No credentials or scopes in labels."""
        lines: list[str] = []
        for key in keys:
            period = period_window(self._kind(key), self.clock())[0]
            with self._lock:
                current = self._key_state(key.id, period, self.key_limit(key))
                total = self._key_state(key.id, "total", self.total_limit(key))
                requests = self._request_usage(key, key.id)
            labels = prometheus_labels((("key", key.id),))
            gauges = {
                "budget_spent_usd": current["spent_usd"],
                "budget_reserved_usd": current["reserved_usd"],
                "budget_limit_usd": current["limit_usd"],
                "key_total_cost_limit_usd": total["limit_usd"],
                "key_total_spent_usd": total["spent_usd"],
                "key_total_reserved_usd": total["reserved_usd"],
                "key_requests_total": requests["used"],
                "key_request_limit": requests["limit"],
                "key_requests_last_minute": requests["last_minute"],
                "key_rate_limit_rpm": requests["rate_limit_rpm"],
                "key_expires_at_seconds": key.expires_at.timestamp() if key.expires_at else None,
            }
            lines.extend(f"gateway_{name}{{{labels}}} {value}" for name, value in gauges.items()
                         if value is not None)
        return "\n".join(lines) + ("\n" if lines else "")

    def clear(self) -> None:
        with self._lock:
            if self.store is not None:
                self.store.clear()
            self._requests.clear()
            self._recent.clear()
            self._holds.clear()
            self._by_task.clear()
            self._key_spent.clear()
            self._key_tasks.clear()
            self._scope_spent.clear()
            self._scope_tasks.clear()
            self._model_spent.clear()
            self._scope_limits.clear()


__all__ = ["BudgetRejection", "CostLedger", "period_window", "utc_now"]
