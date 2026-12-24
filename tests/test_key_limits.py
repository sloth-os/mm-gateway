"""Cross-surface admission, durable counters and resource telemetry."""

import asyncio
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Event

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from mm_gateway.billing import BudgetRejection, CostLedger
from mm_gateway.config import BackendConfig, KeyBudget, KeyConfig, ProxyConfig, RoutingProfile, Settings
from mm_gateway.core.exceptions import ExpiredKeyError, ProviderRequestError, RequestLimitError
from mm_gateway.registry import _PROVIDER_CLASSES
from mm_gateway.schemas.management import ManagedKey
from mm_gateway.server.app import create_app
from tests import conftest as fakes

ADMIN = {"Authorization": "Bearer management-test"}
USER = {"Authorization": "Bearer user-secret"}
ROOT = "/v1/management"
IMAGE = {"input": [{"type": "text", "text": "private prompt"}]}
KEY = KeyConfig(id="limited", key="user-secret", total_request_limit=2, rate_limit_rpm=1)


@pytest.fixture
def limited_settings(monkeypatch):
    monkeypatch.setitem(_PROVIDER_CLASSES, "fake", "FakeProvider")
    monkeypatch.setitem(sys.modules, "mm_gateway.providers.fake", fakes)
    return Settings(
        management_api_key="management-test", poll_interval=0.001,
        keys=[KEY, KeyConfig(id="other", key="other-token")],
        backends=[BackendConfig(name="primary", type="fake", api_key="private-credential",
                                model_aliases={"art": "fake-image-1"})],
        routing_profiles={"cheap": RoutingProfile(name="cheap", optimize="cost")},
        catalog_models={"fake-image-1": {"price": {"per_image": 0.25}}},
        proxies=[ProxyConfig(base_url="https://quota.test", accounts=[
            {"id": "a", "headers": {"Authorization": "secret-a"}},
            {"id": "b", "headers": {"Authorization": "secret-b"}},
        ])],
    )


def _complete(client, task_id):
    for _ in range(100):
        task = client.get("/v1/images/" + task_id, headers=USER).json()
        if task["status"] == "succeeded":
            return
        time.sleep(0.005)
    raise AssertionError("image did not finish")


def _resources(client):
    response = client.get(ROOT + "/metrics", headers=ADMIN)
    assert response.status_code == 200
    for private in ("private prompt", "user-secret", "private-credential", "secret-a", "test-secret-path"):
        assert private not in response.text
    return {(r["kind"], r["name"], r["parent"]): r for r in response.json()["resources"]}


@pytest.mark.parametrize(("name", "value"), [
    ("total_cost_limit_usd", -1), ("total_cost_limit_usd", True),
    ("total_request_limit", -1), ("total_request_limit", 1.5), ("total_request_limit", True),
    ("rate_limit_rpm", 0), ("rate_limit_rpm", -1), ("rate_limit_rpm", 2.5),
])
def test_invalid_key_limits_fail_yaml_and_management_validation(name, value):
    data = {"id": "a", "key": "secret", name: value}
    with pytest.raises(ValueError):
        Settings._from_yaml(json.dumps({"keys": [data]}))
    with pytest.raises(ValueError):
        ManagedKey.model_validate(data)


def test_yaml_and_env_limits(monkeypatch):
    yaml = """
keys:
  - id: env
    key: user-secret
    total_cost_limit_usd: 1.50
    total_request_limit: 0
    rate_limit_rpm: 5
    expires_at: 2099-02-03T14:15:16+02:00
"""
    key = Settings._from_yaml(yaml).keys[0]
    expiry = datetime(2099, 2, 3, 12, 15, 16, tzinfo=UTC)
    assert key == KeyConfig(id="env", key="user-secret", total_cost_limit_usd=1.5,
                            total_request_limit=0, rate_limit_rpm=5, expires_at=expiry)
    assert key.expires_at.tzinfo == UTC
    with pytest.raises(ValueError):
        Settings._from_yaml(yaml.replace("1.50", ".nan"))
    for name, value in (("API_KEY", "user-secret"), ("TOTAL_COST_LIMIT_USD", "1.5"),
                        ("TOTAL_REQUEST_LIMIT", "0"), ("RATE_LIMIT_RPM", "5"),
                        ("API_KEY_EXPIRES_AT", "2099-02-03T12:15:16Z")):
        monkeypatch.setenv("GATEWAY_" + name, value)
    env = Settings._from_legacy_env().keys[0]
    assert (env.total_cost_limit_usd, env.total_request_limit, env.rate_limit_rpm) == (1.5, 0, 5)
    assert env.expires_at == expiry


@pytest.mark.parametrize("expiry", ["2026-02-01", "2026-02-01T12:00:00", "invalid", 0, True])
def test_invalid_or_ambiguous_expiry_is_rejected(expiry):
    data = {"id": "limited", "key": "token", "expires_at": expiry}
    with pytest.raises(ValueError, match="expires_at"):
        Settings._from_yaml(json.dumps({"keys": [data]}))
    with pytest.raises(ValueError, match="expires_at"):
        ManagedKey.model_validate(data)


def test_expiry_boundary_denies_new_work_without_open_key_fallback(limited_settings, monkeypatch):
    expiry = datetime(2099, 1, 1, tzinfo=UTC)
    key = replace(KEY, expires_at=expiry)
    settings = replace(limited_settings, keys=[key, KeyConfig(id="open", key="")])
    now = expiry - timedelta(microseconds=1)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    with TestClient(create_app(settings)) as client:
        monkeypatch.setattr("mm_gateway.config.datetime", Clock)
        assert settings.key_for(key.key) == key
        assert client.get("/v1/models", headers=USER).status_code == 200
        now = expiry
        assert settings.key_for(key.key) is None
        for path in ("/v1/models", "/v1/usage", "/proxy/quota.test/live"):
            denied = client.get(path, headers=USER)
            assert denied.status_code == 401 and denied.json()["code"] == "api_key_expired"
        assert client.post("/v1/images", json=IMAGE, headers=USER).status_code == 401
        assert client.get("/v1/models").status_code == 200
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/proxy/quota.test/live?token=user-secret"):
                pytest.fail("Expired key accepted")
        assert exc.value.code == 4401
        with pytest.raises(ExpiredKeyError):
            client.app.state.ledger.admit_proxy(key)
        usage = client.get(ROOT + "/usage", headers=ADMIN).json()["data"]
        assert usage[0]["usage"]["expired"] is True
        assert all(item["usage"]["requests"]["used"] == 0 for item in usage)
        assert not client.app.state.registry.providers["primary"].image_calls


def test_expired_open_key_no_longer_allows_anonymous_access(limited_settings):
    expired = replace(KEY, key="", expires_at=datetime(2000, 1, 1, tzinfo=UTC))
    with TestClient(create_app(replace(limited_settings, keys=[expired]))) as client:
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers=USER).status_code == 401
        assert client.get(ROOT + "/status", headers=ADMIN).status_code == 200


def test_expiry_edit_persistence_and_renewal_preserve_usage(limited_settings, tmp_path):
    settings = replace(limited_settings, management_config_path=str(tmp_path / "management.json"))

    def change_expiry(client, value):
        current = client.get(ROOT + "/config", headers=ADMIN)
        key = current.json()["config"]["keys"][0]
        assert key["key"] == "[redacted]"
        result = client.put(ROOT + "/keys/limited", json={**key, "expires_at": value},
                            headers={**ADMIN, "If-Match": current.headers["ETag"]})
        assert "user-secret" not in result.text
        return result

    with TestClient(create_app(settings)) as client:
        assert change_expiry(client, "2030-01-01T00:00").status_code == 422
        result = change_expiry(client, "2099-01-01T07:00:00-05:00")
        assert result.status_code == 200
        assert result.json()["config"]["keys"][0]["expires_at"] == "2099-01-01T12:00:00Z"
        assert client.get("/v1/usage", headers=USER).json()["expires_at"] == "2099-01-01T12:00:00Z"
        assert 'gateway_key_expires_at_seconds{key="limited"}' in client.get("/metrics").text
        task = client.post("/v1/images", json=IMAGE, headers=USER)
        _complete(client, task.json()["id"])
        assert change_expiry(client, "2000-01-01T00:00:00Z").status_code == 200
        assert client.get("/v1/images/" + task.json()["id"], headers=USER).status_code == 401
    with TestClient(create_app(settings)) as client:
        assert client.get("/v1/usage", headers=USER).status_code == 401
        assert change_expiry(client, None).status_code == 200
        usage = client.get("/v1/usage", headers=USER).json()
        assert not usage["expired"] and "expires_at" not in usage
        assert usage["requests"]["used"] == 1 and usage["total"]["spent_usd"] == 0.25
        assert "gateway_key_expires_at_seconds" not in client.get("/metrics").text


def test_total_spend_survives_a_period_boundary_and_includes_older_reservations():
    now = datetime(2026, 12, 31, 23, 59, tzinfo=UTC)
    ledger = CostLedger(clock=lambda: now)
    key = KeyConfig(id="a", key="token", total_cost_limit_usd=1.0, budget=KeyBudget(limit_usd=0.9))
    kwargs = dict(scope=None, client_limit=None, model="m", modality="image", count_request=True)
    held = ledger.hold(key, amount=0.7, **kwargs)
    assert isinstance(held, int)
    ledger.bind(held, modality="image", backend="b", task_id="t")
    now += timedelta(minutes=2)
    assert ledger.usage(key)["key"]["reserved_usd"] == 0
    assert ledger.usage(key)["total"]["reserved_usd"] == 0.7
    refused = ledger.hold(key, amount=0.4, **kwargs)
    assert isinstance(refused, BudgetRejection) and refused.budget == "total"
    assert ledger.usage(key)["requests"]["used"] == 1
    ledger.settle(modality="image", backend="b", task_id="t", cost=0.6, source="provider")
    assert ledger.usage(key)["total"]["remaining_usd"] == 0.4
    assert ledger.usage(key)["key"]["spent_usd"] == 0
    assert ledger.check(key, None, None, 0.4) is None
    legacy = replace(key, budget=KeyBudget(limit_usd=0.5, period="total"))
    assert ledger.usage(legacy)["total"]["limit_usd"] == 0.5
    assert ledger.usage(legacy)["key"]["spent_usd"] == 0.6


def test_admission_is_atomic_across_proxy_and_generation_and_live_rate_changes():
    now = 0.0
    ledger = CostLedger(timer=lambda: now)
    key = replace(KEY, total_request_limit=7, rate_limit_rpm=5)

    def submit(index):
        try:
            if index % 2:
                ledger.admit_proxy(key)
            else:
                ledger.hold(key, scope=None, client_limit=None, model="m", modality="image",
                            amount=0.1, count_request=True)
        except RequestLimitError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=12) as pool:
        assert sum(pool.map(submit, range(50))) == 5
    assert ledger.usage(key)["requests"]["last_minute"] == 5
    now = 59.01
    with pytest.raises(RequestLimitError) as exc:
        ledger.admit_proxy(key)
    assert exc.value.retry_after == 1
    now = 60
    ledger.admit_proxy(key)
    now = 70
    ledger.admit_proxy(key)
    assert ledger.usage(replace(key, rate_limit_rpm=1))["requests"]["retry_after_seconds"] == 60
    now = 130
    with pytest.raises(RequestLimitError) as exc:
        ledger.admit_proxy(key)
    assert exc.value.code == "request_limit_exceeded" and exc.value.retry_after is None
    assert ledger.usage(key)["requests"]["used"] == 7


def test_limits_usage_resource_activity_and_live_key_rotation(limited_settings):
    now = 10.0
    app = create_app(limited_settings, ledger=CostLedger(timer=lambda: now))
    with TestClient(app) as client:
        assert _resources(client)["key", "other", None]["last_seen"] is None
        body = {**IMAGE, "model": "art", "routing": {"profile": "cheap"}}
        headers = {**USER, "Idempotency-Key": "retry"}
        assert client.post("/v1/images/estimate", json=body, headers=USER).status_code == 200
        response = client.post("/v1/images", json=body, headers=headers)
        assert response.status_code == 202, response.text
        _complete(client, response.json()["id"])
        replay = client.post("/v1/images", json=body, headers=headers)
        assert replay.headers["Idempotency-Replayed"] == "true"
        blocked = client.post("/v1/videos", json=IMAGE, headers=USER)
        assert blocked.status_code == 429 and blocked.json()["code"] == "rate_limit_exceeded"
        assert blocked.headers["Retry-After"] == "60"
        assert blocked.headers["content-type"] == "application/problem+json"
        usage = client.get("/v1/usage", headers=USER).json()
        assert usage["requests"] == {"limit": 2, "used": 1, "remaining": 1, "rate_limit_rpm": 1,
                                      "rate_remaining": 0, "last_minute": 1, "retry_after_seconds": 60}
        assert client.get(ROOT + "/usage?key_id=limited", headers=ADMIN).json()["data"][0]["usage"]["requests"] == usage["requests"]
        resources = _resources(client)
        for kind, name, parent in (("key", "limited", None), ("account", "default", "primary"),
                                   ("backend", "primary", None), ("model", "fake-image-1", "image"),
                                   ("alias", "art", None), ("modality", "image", None), ("profile", "cheap", None)):
            row = resources[kind, name, parent]
            assert row["succeeded"] == 1 and row["in_flight"] == 0
            assert row["spent_usd"] == 0.25
            assert row["mean_duration_s"] is not None and row["last_seen"] is not None
        assert resources["key", "limited", None]["rejected"] == 1
        assert resources["route", "/v1/images/{image_id}", "GET"]["succeeded"] >= 1
        task = client.get(ROOT + "/tasks", headers=ADMIN).json()["data"][0]
        assert task["cost_usd"] == task["estimated_cost_usd"] == 0.25
        assert task["attempts"] == 1 and task["account"] == "default" and task["duration_s"] > 0
        assert "private prompt" not in json.dumps(task)
        config = client.get(ROOT + "/config", headers=ADMIN)
        changed = config.json()["config"]["keys"][0]
        changed.update(key="rotated", total_cost_limit_usd=0.5)
        result = client.put(ROOT + "/keys/limited", headers={**ADMIN, "If-Match": config.headers["ETag"]},
                            json=changed)
        assert result.status_code == 200 and "rotated" not in result.text
        token = {"Authorization": "Bearer rotated"}
        assert client.post("/v1/images", json=IMAGE, headers=token).status_code == 429
        now += 60
        assert client.post("/v1/images", json=IMAGE, headers=token).status_code == 202
        denied = client.post("/v1/images", json=IMAGE, headers=token)
        assert denied.status_code == 402 and denied.json()["budget"]["remaining_usd"] == 0
        assert client.post("/v1/images", json=IMAGE, headers={"Authorization": "Bearer other-token"}).status_code == 202
        metrics = client.get("/metrics").text
        assert 'gateway_key_requests_total{key="limited"} 2' in metrics
        assert 'gateway_request_rejections_total{key="limited",reason="rate"}' in metrics
        assert "rotated" not in metrics and "user-secret" not in metrics


def test_proxy_retries_and_websocket_handshakes_share_one_quota(limited_settings):
    settings = replace(limited_settings, keys=[replace(KEY, total_request_limit=1)])
    with respx.mock, TestClient(create_app(settings)) as client:
        upstream = respx.get("https://quota.test/test-secret-path").mock(
            side_effect=[httpx.Response(429), httpx.Response(200, text="ok")])
        url = "/proxy/quota.test/test-secret-path"
        assert client.get(url, headers=USER).text == "ok"
        assert upstream.call_count == 2
        blocked = client.post("/v1/images", json=IMAGE, headers=USER)
        assert blocked.status_code == 429 and blocked.json()["code"] == "request_limit_exceeded"
        assert "Retry-After" not in blocked.headers
        assert client.get(url, headers=USER).status_code == 429
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(url, headers=USER):
                pytest.fail("WebSocket admission bypassed the request limit")
        assert exc.value.code == 4429
        resources = _resources(client)
        assert resources["proxy", "quota.test", None]["succeeded"] == 1
        assert resources["proxy", "quota.test", None]["rejected"] == 2
        assert sum(row["failed"] for row in resources.values() if row["kind"] == "proxy_account") == 1
        assert client.get("/v1/usage", headers=USER).json()["requests"]["used"] == 1


def test_admitted_websocket_keeps_the_token_private_and_counts_once(limited_settings, monkeypatch):
    async def bridge(proxy, path, query, headers, websocket, *, activity):
        await websocket.accept()
        await websocket.send_text(query)
        await websocket.close()
        return True

    monkeypatch.setattr("mm_gateway.server.routes.proxy_routes.bridge_websocket", bridge)
    with TestClient(create_app(limited_settings)) as client:
        url = "/proxy/quota.test/live?a=x%20y&access_token=user%2Dsecret&a=z"
        with client.websocket_connect(url) as websocket:
            assert websocket.receive_text() == "a=x%20y&a=z"
        assert client.get("/v1/usage", headers=USER).json()["requests"]["used"] == 1
        assert client.get("/proxy/quota.test/live", headers=USER).status_code == 429
        assert _resources(client)["proxy", "quota.test", None]["succeeded"] == 1


def test_provider_rate_limit_is_a_failed_admission_not_a_gateway_rejection(limited_settings, monkeypatch):
    async def busy(self, request, *, sync=None):
        raise ProviderRequestError("upstream busy", provider=self.name, status_code=429)

    monkeypatch.setattr(fakes.FakeProvider, "create_image_task", busy)
    with TestClient(create_app(limited_settings)) as client:
        assert client.post("/v1/images", headers=USER, json=IMAGE).status_code == 429
        blocked = client.post("/v1/images", headers=USER, json=IMAGE)
        assert blocked.json()["code"] == "rate_limit_exceeded"
        resources = _resources(client)
        key = resources["key", "limited", None]
        backend = resources["backend", "primary", None]
        assert (key["failed"], key["rejected"], key["in_flight"]) == (1, 1, 0)
        assert (backend["failed"], backend["rejected"], backend["requests"]) == (1, 0, 1)
        usage = client.get("/v1/usage", headers=USER).json()
        assert usage["requests"]["used"] == 1
        assert usage["total"]["reserved_usd"] == usage["total"]["spent_usd"] == 0


@pytest.fixture
def pending_image(monkeypatch):
    release = Event()
    poll = fakes.FakeProvider.get_image_task

    async def delayed(self, task_id):
        while not release.is_set():
            await asyncio.sleep(0.001)
        return await poll(self, task_id)

    monkeypatch.setattr(fakes.FakeProvider, "get_image_task", delayed)
    return release


def test_expiry_during_an_accepted_task_preserves_its_charge(limited_settings, pending_image):
    with TestClient(create_app(limited_settings)) as client:
        task = client.post("/v1/images", headers=USER, json=IMAGE)
        assert task.status_code == 202
        config = client.get(ROOT + "/config", headers=ADMIN)
        key = config.json()["config"]["keys"][0]
        key["expires_at"] = "2000-01-01T00:00:00Z"
        assert client.put(ROOT + "/keys/limited", json=key,
                          headers={**ADMIN, "If-Match": config.headers["ETag"]}).status_code == 200
        pending_image.set()
        assert client.get("/v1/images/" + task.json()["id"], headers=USER).status_code == 401
        for _ in range(100):
            usage = client.get(ROOT + "/usage?key_id=limited", headers=ADMIN).json()["data"][0]["usage"]
            if usage["total"]["tasks"] == 1:
                break
            time.sleep(0.005)
        assert usage["expired"] and usage["requests"]["used"] == 1
        assert usage["total"]["spent_usd"] == 0.25 and usage["total"]["reserved_usd"] == 0


def test_in_flight_activity_and_recovery_from_busy_usage_store(limited_settings, tmp_path, pending_image):
    path = tmp_path / "usage.sqlite3"
    settings = replace(limited_settings, usage_state_path=str(path), keys=[replace(KEY, rate_limit_rpm=None)])
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/images", headers=USER, json=IMAGE)
        assert response.status_code == 202
        row = _resources(client)["backend", "primary", None]
        assert row["in_flight"] == 1 and row["mean_duration_s"] is None
        assert client.get("/v1/usage", headers=USER).json()["total"]["reserved_usd"] == 0.25
        lock = sqlite3.connect(path)
        try:
            lock.execute("BEGIN IMMEDIATE")
            pending_image.set()
            _complete(client, response.json()["id"])
            row = _resources(client)["backend", "primary", None]
            assert row["in_flight"] == 0 and row["spent_usd"] == 0.25
            problem = client.post("/v1/images", headers=USER, json=IMAGE)
            assert problem.status_code == 503 and problem.json()["code"] == "usage_store_error"
            assert client.get("/v1/usage", headers=USER).json()["requests"]["used"] == 1
        finally:
            lock.close()
        next_task = client.post("/v1/images", headers=USER, json=IMAGE)
        _complete(client, next_task.json()["id"])
    with TestClient(create_app(settings)) as client:
        usage = client.get("/v1/usage", headers=USER).json()
        assert usage["requests"]["used"] == usage["total"]["tasks"] == 2
        assert usage["total"]["spent_usd"] == 0.5


def test_restart_preserves_settled_cost_and_request_totals_without_metrics(limited_settings, tmp_path):
    settings = replace(limited_settings, management_config_path=str(tmp_path / "management.json"),
                       enable_metrics=False)
    with TestClient(create_app(settings)) as client:
        config = client.get(ROOT + "/config", headers=ADMIN)
        key = config.json()["config"]["keys"][0]
        key.update(total_cost_limit_usd=0.25, total_request_limit=10)
        assert client.put(ROOT + "/keys/limited", headers={**ADMIN, "If-Match": config.headers["ETag"]},
                          json=key).status_code == 200
        task = client.post("/v1/images", headers=USER, json={
            **IMAGE, "routing": {"budget": {"scope": "test", "limit_usd": 0.25}},
        })
        _complete(client, task.json()["id"])
    with TestClient(create_app(settings)) as client:
        usage = client.get("/v1/usage", headers=USER).json()
        assert usage["total"]["spent_usd"] == usage["models"][0]["spent_usd"] == 0.25
        assert usage["scopes"][0]["remaining_usd"] == 0
        assert usage["requests"]["used"] == 1 and usage["requests"]["remaining"] == 9
        assert usage["requests"]["last_minute"] == 0
        assert client.post("/v1/images", headers=USER, json=IMAGE).status_code == 402
        assert _resources(client) == {}
        assert client.get("/metrics").text == ""
    for path in tmp_path.glob("*.sqlite3*"):
        assert path.stat().st_mode & 0o077 == 0
        assert b"user-secret" not in path.read_bytes()
