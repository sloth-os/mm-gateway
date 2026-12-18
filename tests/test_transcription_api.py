"""Transcription across routing, capabilities, estimates, budgets, settlement, ownership, REST and MCP."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import types
import wave

import httpx
import pytest

from mm_gateway.config import BackendConfig, KeyBudget, KeyConfig, Settings
from mm_gateway.providers._transcription import Piece, TranscriptionFailure, TranscriptionTaskMixin, transcript
from mm_gateway.schemas.transcription import TranscriptionUsage
from mm_gateway.server.app import create_app
from tests.test_mcp_server import _client


def wav_uri(seconds: float = 2.0) -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(b"\x00\x00" * int(8000 * seconds))
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


class FakeTranscriber(TranscriptionTaskMixin):
    name = "fake_stt"
    transcription_models = ["stt-basic", "stt-full"]

    def __init__(self, backend):
        super().__init__(backend)
        self.calls = []

    async def _transcribe(self, request):
        self.calls.append(request)
        if self.backend.extra.get("fail"):
            raise TranscriptionFailure("The recording could not be downloaded.")
        if self.backend.extra.get("upstream_error"):
            raise RuntimeError("upstream said sk-secret-key")
        words = [Piece("Hello.", 0.0, 0.8, "a"), Piece("Hi.", 1.0, 1.6, "b")]
        cost = self.backend.extra.get("provider_cost")
        return (transcript(request, language="english", duration=request.audio_seconds or 2.0, words=words),
                TranscriptionUsage(input_duration_seconds=request.audio_seconds or 2.0, cost=cost))


@pytest.fixture
def stt_app(monkeypatch):
    from mm_gateway import registry

    monkeypatch.setitem(registry._PROVIDER_CLASSES, "fake_stt", "FakeTranscriber")
    monkeypatch.setitem(sys.modules, "mm_gateway.providers.fake_stt",
                        types.SimpleNamespace(FakeTranscriber=FakeTranscriber))

    def make(*, extra=None, budget=None):
        backend = BackendConfig(name="stt", type="fake_stt", api_key="test", extra=extra or {})
        return create_app(Settings(
            backends=[backend], poll_interval=0.001, mcp_enabled=True,
            keys=[KeyConfig(id="alice", key="alice", budget=budget), KeyConfig(id="bob", key="bob")],
            catalog_models={
                "stt-basic": {"modality": "transcription", "supports_diarization": False,
                              "supports_word_timestamps": False, "price": {"per_input_second": 0.001}},
                "stt-full": {"modality": "transcription", "supports_diarization": True,
                             "supports_word_timestamps": True, "price": {"per_input_second": 0.002}},
            },
        ))
    return make


def body(uri=None, **parameters):
    return {"input": [{"type": "audio", "uri": uri or wav_uri()}], "parameters": parameters,
            "metadata": {"call": 7}}


def client(app, key="alice"):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway",
                             headers={"authorization": f"Bearer {key}"})


async def finished(http, location):
    for _ in range(200):
        response = await http.get(location)
        response.raise_for_status()
        if response.json()["status"] in {"succeeded", "failed"}:
            return response.json()
        await asyncio.sleep(0.002)
    raise AssertionError("transcription did not finish")


async def test_transcribe_poll_and_settle_by_the_seconds_read(stt_app):
    app = stt_app()
    async with app.router.lifespan_context(app), client(app) as http:
        created = await http.post("/v1/transcriptions", json={**body(), "model": "stt-basic"},
                                  headers={"idempotency-key": "t-1"})
        assert created.status_code == 202, created.text
        resource = created.json()
        assert resource["id"].startswith("trn_") and resource["object"] == "transcription"
        assert created.headers["location"].endswith(f"/v1/transcriptions/{resource['id']}")
        done = await finished(http, created.headers["location"])
        assert done["status"] == "succeeded" and done["metadata"] == {"call": 7}
        output = done["outputs"][0]
        assert output == {"text": "Hello. Hi.", "language": "en", "duration_seconds": 2.0}
        assert done["usage"] == {"cost": 0.002, "cost_source": "usage", "currency": "USD",
                                 "input_duration_seconds": 2.0}
        replay = await http.post("/v1/transcriptions", json={**body(), "model": "stt-basic"},
                                 headers={"idempotency-key": "t-1"})
        assert replay.json() == resource and replay.headers["idempotency-replayed"] == "true"
        conflict = await http.post("/v1/transcriptions", json={**body(), "model": "stt-full"},
                                   headers={"idempotency-key": "t-1"})
        assert conflict.status_code == 409
        usage = (await http.get("/v1/usage")).json()
        assert usage["key"]["spent_usd"] == pytest.approx(0.002)
        assert {m["model"]: m["modality"] for m in usage["models"]} == {"stt-basic": "transcription"}


async def test_auto_routing_sends_speaker_labels_only_to_a_model_that_has_them(stt_app):
    app = stt_app()
    async with app.router.lifespan_context(app), client(app) as http:
        created = await http.post("/v1/transcriptions", json=body(diarization=True, timestamps="word"))
        done = await finished(http, created.headers["location"])
        assert done["model"] == "stt-full"
        output = done["outputs"][0]
        assert [(s["text"], s["speaker"]) for s in output["segments"]] == [("Hello.", "speaker_0"),
                                                                           ("Hi.", "speaker_1")]
        assert [w["start_seconds"] for w in output["words"]] == [0.0, 1.0]
        pinned = await http.post("/v1/transcriptions", json={**body(diarization=True), "model": "stt-basic"})
        assert pinned.status_code == 422
        estimate = (await http.post("/v1/transcriptions/estimate", json=body(diarization=True))).json()
        reasons = {c["model"]: c.get("reason") for c in estimate["candidates"]}
        assert estimate["model"] == "stt-full" and reasons == {"stt-full": None, "stt-basic": "limits"}


async def test_estimates_price_known_lengths_only(stt_app):
    app = stt_app()
    async with app.router.lifespan_context(app), client(app) as http:
        measured = (await http.post("/v1/transcriptions/estimate",
                                    json={**body(uri=wav_uri(30)), "model": "stt-basic"})).json()
        assert measured["estimated_cost"] == 0.03
        remote = {"input": [{"type": "audio", "uri": "https://media.example.test/a.mp3"}]}
        unknown = (await http.post("/v1/transcriptions/estimate", json={**remote, "model": "stt-basic"})).json()
        assert "estimated_cost" not in unknown and unknown["model"] == "stt-basic"
        declared = {"input": [{"type": "audio", "uri": "https://media.example.test/a.mp3", "duration_seconds": 600}]}
        priced = (await http.post("/v1/transcriptions/estimate", json={**declared, "model": "stt-full"})).json()
        assert priced["estimated_cost"] == 1.2
        cheapest = (await http.post("/v1/transcriptions/estimate",
                                    json={**declared, "routing": {"optimize": "cost"}})).json()
        assert cheapest["model"] == "stt-basic"


async def test_budgets_need_a_known_length_and_refuse_what_they_cannot_absorb(stt_app):
    app = stt_app(budget=KeyBudget(limit_usd=0.05))
    async with app.router.lifespan_context(app), client(app) as http:
        unknown = await http.post("/v1/transcriptions", json={"input": [
            {"type": "audio", "uri": "https://media.example.test/a.mp3"}]})
        assert unknown.status_code == 422 and unknown.json()["code"] == "cost_limit_exceeded"
        too_long = await http.post("/v1/transcriptions", json={"input": [
            {"type": "audio", "uri": "https://media.example.test/a.mp3", "duration_seconds": 3600}]})
        assert too_long.status_code == 402
        assert app.state.registry.transcription_provider("stt").calls == []
        fits = await http.post("/v1/transcriptions", json=body())
        assert (await finished(http, fits.headers["location"]))["status"] == "succeeded"


async def test_failures_are_cached_settle_nothing_and_never_leak(stt_app):
    app = stt_app(extra={"upstream_error": True})
    async with app.router.lifespan_context(app), client(app) as http:
        created = await http.post("/v1/transcriptions", json=body())
        done = await finished(http, created.headers["location"])
        assert done["status"] == "failed" and done["error"]["message"] == "Transcription failed."
        assert "secret" not in json.dumps(done) and "usage" not in done
        assert len(app.state.registry.transcription_provider("stt").calls) == 1
        assert (await http.get("/v1/usage")).json()["key"]["spent_usd"] == 0
    app = stt_app(extra={"fail": True})
    async with app.router.lifespan_context(app), client(app) as http:
        created = await http.post("/v1/transcriptions", json=body())
        done = await finished(http, created.headers["location"])
        assert done["error"]["message"] == "The recording could not be downloaded."


async def test_a_provider_reported_cost_settles_the_task(stt_app):
    app = stt_app(extra={"provider_cost": 0.0123})
    async with app.router.lifespan_context(app), client(app) as http:
        created = await http.post("/v1/transcriptions", json={**body(), "model": "stt-basic"})
        done = await finished(http, created.headers["location"])
        assert done["usage"]["cost"] == 0.0123 and done["usage"]["cost_source"] == "provider"
        assert (await http.get("/v1/usage")).json()["key"]["spent_usd"] == pytest.approx(0.0123)


async def test_transcriptions_belong_to_the_key_that_made_them(stt_app):
    app = stt_app()
    async with app.router.lifespan_context(app), client(app) as alice, client(app, "bob") as bob:
        created = await alice.post("/v1/transcriptions", json=body())
        assert (await bob.get(created.headers["location"])).status_code == 403
        assert (await alice.get(created.headers["location"])).status_code == 200


async def test_models_and_limits_list_the_transcription_modality(stt_app):
    app = stt_app()
    async with app.router.lifespan_context(app), client(app) as http:
        models = (await http.get("/v1/models", params={"modality": "transcription"})).json()["data"]
        assert {m["id"] for m in models} == {"stt-basic", "stt-full"}
        limits = (await http.get("/v1/models/limits", params={"modality": "transcription"})).json()["data"]
        full = next(m for m in limits if m["id"] == "stt-full")["limits"]
        assert full["supports_diarization"] is True and full["price"]["per_input_second"] == 0.002


@pytest.mark.parametrize("payload", [
    {"input": [{"type": "audio", "uri": "data:image/png;base64,AAAA"}]},
    {"input": [{"type": "audio", "uri": "file:///etc/passwd"}]},
    {"input": [{"type": "audio", "uri": "data:audio/wav;base64,!bad"}]},
    {"input": []},
    {"input": [{"type": "audio", "uri": "https://a.example/x.mp3"}, {"type": "audio", "uri": "https://a.example/y.mp3"}]},
    {"input": [{"type": "text", "text": "hello"}]},
    {"input": [{"type": "audio", "uri": "https://a.example/x.mp3"}], "parameters": {"max_speakers": 2}},
    {"input": [{"type": "audio", "uri": "https://a.example/x.mp3"}], "parameters": {"response_format": "srt"}},
    {"input": [{"type": "audio", "uri": "https://a.example/x.mp3", "duration_seconds": 0}]},
    {"input": [{"type": "audio", "uri": "https://a.example/x.mp3"}], "parameters": {"timestamps": "character"}},
])
async def test_strict_contract_rejects_invalid_requests(stt_app, payload):
    app = stt_app()
    async with app.router.lifespan_context(app), client(app) as http:
        response = await http.post("/v1/transcriptions", json=payload)
        assert response.status_code == 422, response.text
        assert response.headers["content-type"] == "application/problem+json"


async def test_mcp_tools_make_the_same_resources(stt_app):
    app = stt_app()
    async with _client(app, "alice") as session:
        args = {"input": [{"type": "audio", "uri": wav_uri()}], "parameters": {"timestamps": "segment"},
                "model": "stt-basic", "idempotency_key": "mcp-t"}
        result = await session.call_tool("create_transcription", args)
        assert not result.is_error, result.content
        created = json.loads(result.content[0].text)
        replay = await session.call_tool("create_transcription", args)
        assert json.loads(replay.content[0].text) == created
        for _ in range(200):
            got = json.loads((await session.call_tool("get_transcription", {"id": created["id"]})).content[0].text)
            if got["status"] == "succeeded":
                break
            await asyncio.sleep(0.002)
        assert [s["text"] for s in got["outputs"][0]["segments"]] == ["Hello.", "Hi."]
        estimate = await session.call_tool("estimate_cost", {
            "modality": "transcription", "input": [{"type": "audio", "uri": wav_uri(10)}], "model": "stt-full"})
        assert json.loads(estimate.content[0].text)["estimated_cost"] == 0.02
