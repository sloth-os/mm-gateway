"""Voice design and the updated MiniMax cloning, from adapter wire bodies to the REST, MCP and estimate surfaces."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import types

import httpx
import pytest
from pydantic import ValidationError as SchemaError

from mm_gateway.config import BackendConfig, KeyConfig, Settings
from mm_gateway.core.base import Provider
from mm_gateway.models.limits import ModelLimits, limits_for
from mm_gateway.models.pricing import ModelPrice, builtin_prices, estimate_cost
from mm_gateway.providers._speech import CreatedVoice, SpeechDesignMixin, SpeechTaskMixin, inline_audio, preview_audio
from mm_gateway.providers.elevenlabs import ElevenLabsProvider
from mm_gateway.providers.minimax import MiniMaxProvider
from mm_gateway.providers.openai import OpenAIProvider
from mm_gateway.schemas.api import VoiceCloneRequest, VoiceDesignRequest
from mm_gateway.schemas.audio import AudioUsage
from mm_gateway.server.app import create_app
from mm_gateway.translators.rest import from_voice_design_request, from_voice_request
from tests.test_mcp_server import _client

MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00"
DESCRIPTION = "A calm, warm adult narrator with a gentle, steady pace and a clear, friendly tone."
PREVIEW = "Welcome back. Tonight we follow the river north, to where the old mill still turns and the valley opens."


def provider(cls, *, models=None, **extra):
    instance = cls.__new__(cls)
    Provider.__init__(instance, BackendConfig(name=cls.name, type=cls.name, api_key="provider-secret",
                                              models=models, extra=extra))
    return instance


def design(model, *, description=DESCRIPTION, **parameters):
    return from_voice_design_request(VoiceDesignRequest(
        model=model, input=[{"type": "text", "text": description}], parameters={"name": "Narrator", **parameters}))


def clone(model, *samples, **parameters):
    samples = samples or ({"type": "audio", "uri": "data:audio/wav;base64,c2FtcGxl"},)
    return from_voice_request(VoiceCloneRequest(model=model, input=list(samples),
                                                parameters={"name": "Speaker", **parameters},
                                                consent={"granted": True}))


# --------------------------------------------------------------------------- #
# Public schema
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("samples,match", [
    ([{"type": "audio", "uri": "data:audio/wav;base64,cA==", "role": "prompt", "transcript": "Hi."}],
     "at least one sample"),
    ([{"type": "audio", "uri": "data:audio/wav;base64,cw=="},
      {"type": "audio", "uri": "data:audio/wav;base64,cA==", "role": "prompt"}], "requires its transcript"),
    ([{"type": "audio", "uri": "data:audio/wav;base64,cw=="},
      {"type": "audio", "uri": "data:audio/wav;base64,cA==", "role": "prompt", "transcript": "One."},
      {"type": "audio", "uri": "data:audio/wav;base64,cA==", "role": "prompt", "transcript": "Two."}],
     "at most one prompt"),
])
def test_clone_sample_roles_are_validated(samples, match):
    with pytest.raises(SchemaError, match=match):
        VoiceCloneRequest(input=samples, parameters={"name": "x"}, consent={"granted": True})


def test_design_needs_a_description_and_takes_no_consent():
    with pytest.raises(SchemaError, match="description"):
        VoiceDesignRequest(input=[{"type": "text", "text": "   "}], parameters={"name": "x"})
    with pytest.raises(SchemaError):
        VoiceDesignRequest(input=[{"type": "text", "text": "warm"}], parameters={"name": "x"},
                           consent={"granted": True})
    request = from_voice_design_request(VoiceDesignRequest(
        input=[{"type": "text", "text": "Warm narrator."}, {"type": "text", "text": "Slow pace."}],
        parameters={"name": "x", "language": "en-GB"}))
    assert request.model == "auto" and request.description == "Warm narrator.\nSlow pace."


# --------------------------------------------------------------------------- #
# MiniMax
# --------------------------------------------------------------------------- #


async def test_minimax_clone_sends_prompt_clip_transcript_check_preview_language_and_normalization(respx_mock):
    p = provider(MiniMaxProvider)
    uploads = respx_mock.post("https://api.minimax.io/v1/files/upload").mock(side_effect=[
        httpx.Response(200, json={"file": {"file_id": 11}, "base_resp": {"status_code": 0}}),
        httpx.Response(200, json={"file": {"file_id": 22}, "base_resp": {"status_code": 0}}),
    ])
    cloned = respx_mock.post("https://api.minimax.io/v1/voice_clone").mock(return_value=httpx.Response(200, json={
        "input_sensitive": {"type": 0}, "demo_audio": "https://cdn.example/demo.mp3",
        "extra_info": {"usage_characters": 21}, "base_resp": {"status_code": 0},
    }))
    task = await p.create_voice_task(clone(
        "speech-2.8-hd",
        {"type": "audio", "uri": "data:audio/wav;base64,c2FtcGxl", "transcript": "This is my voice."},
        {"type": "audio", "uri": "data:audio/mpeg;base64,cHJvbXB0", "role": "prompt", "transcript": "Hello there."},
        preview_text="A short preview line.", language="fr", normalize_volume=True, remove_background_noise=False,
    ))
    result = await p.get_voice_task(task.task_id)
    assert result.status == "succeeded" and result.kind == "cloned", result.error
    purposes = [call.request.content.split(b'name="purpose"\r\n\r\n')[1].split(b"\r\n")[0]
                for call in uploads.calls]
    assert purposes == [b"voice_clone", b"prompt_audio"]
    assert json.loads(cloned.calls[0].request.content) == {
        "file_id": 11, "voice_id": result.native_voice_id,
        "clone_prompt": {"prompt_audio": 22, "prompt_text": "Hello there."},
        "text_validation": "This is my voice.", "need_noise_reduction": False, "need_volume_normalization": True,
        "language_boost": "French", "text": "A short preview line.", "model": "speech-2.8-hd",
    }
    assert result.preview.uri == "https://cdn.example/demo.mp3" and result.preview.mime_type == "audio/mpeg"
    assert result.usage.input_characters == 21


@pytest.mark.parametrize("request_,reason", [
    (lambda: clone("speech-2.8-hd", {"type": "audio", "uri": "data:audio/wav;base64,cw==", "transcript": "x" * 201}),
     "200 characters"),
    (lambda: clone("speech-2.8-hd", {"type": "audio", "uri": "data:audio/wav;base64,cw=="},
                   {"type": "audio", "uri": "data:audio/wav;base64,cA==", "role": "prompt", "transcript": "No stop"}),
     "punctuation"),
    (lambda: clone("speech-02-hd", language="fa"), "language"),
    (lambda: design("speech-2.8-hd"), "preview text"),
    (lambda: design("speech-2.8-hd", preview_text="x" * 501), "preview text"),
    (lambda: design("speech-2.8-hd", preview_text=PREVIEW, language="en"), "language"),
])
def test_minimax_preflight_rejects_what_it_cannot_carry(request_, reason):
    request = request_()
    assert reason in provider(MiniMaxProvider).audio_request_error(request, request.model)


async def test_minimax_design_returns_the_voice_and_its_preview(respx_mock):
    p = provider(MiniMaxProvider)
    route = respx_mock.post("https://api.minimax.io/v1/voice_design").mock(return_value=httpx.Response(200, json={
        "voice_id": "ttv-voice-1", "trial_audio": MP3.hex(), "base_resp": {"status_code": 0},
    }))
    task = await p.create_voice_design_task(design("speech-2.8-turbo", preview_text=PREVIEW))
    assert task.kind == "designed" and task.status == "pending" and not route.called
    results = await asyncio.gather(p.get_voice_task(task.task_id), p.get_voice_task(task.task_id))
    assert route.call_count == 1 and all(r.status == "succeeded" for r in results)
    # MiniMax's own API takes no model: none is sent unless an aggregator names one.
    assert json.loads(route.calls[0].request.content) == {"prompt": DESCRIPTION, "preview_text": PREVIEW}
    result = results[0]
    assert result.native_voice_id == "ttv-voice-1" and result.voice_model is None
    assert result.preview.mime_type == "audio/mpeg"
    assert base64.b64decode(result.preview.uri.partition(",")[2]) == MP3


async def test_minimax_on_an_aggregator_endpoint_with_its_own_design_key_and_model(respx_mock):
    p = provider(MiniMaxProvider, audio_base_url="https://agg.example/v1", voice_design_api_key="design-secret",
                 voice_design_base_url="https://design.example/v1/", voice_design_model="minimax-voice-design")
    designed = respx_mock.post("https://design.example/v1/voice_design").mock(return_value=httpx.Response(
        200, json={"voice_id": "ttv-voice-2", "trial_audio": MP3.hex(), "base_resp": {"status_code": 0}}))
    spoken = respx_mock.post("https://agg.example/v1/t2a_v2").mock(return_value=httpx.Response(200, json={
        "data": {"audio": b"audio".hex(), "status": 2}, "base_resp": {"status_code": 0}, "extra_info": {},
    }))
    task = await p.create_voice_design_task(design("minimax-speech-2.8-turbo", preview_text=PREVIEW))
    assert (await p.get_voice_task(task.task_id)).status == "succeeded"
    request = designed.calls[0].request
    assert request.headers["authorization"] == "Bearer design-secret"
    assert json.loads(request.content)["model"] == "minimax-voice-design"
    from tests.test_providers_audio import speech
    req = speech("minimax-speech-2.8-turbo")
    req.native_voice_id = "ttv-voice-2"
    audio = await p.create_audio_task(req)
    assert (await p.get_audio_task(audio.task_id)).status == "succeeded"
    # The /v1 of a ".../v1" endpoint is not doubled, and speech keeps the backend's own key.
    assert spoken.calls[0].request.headers["authorization"] == "Bearer provider-secret"
    body = json.loads(spoken.calls[0].request.content)
    assert body["model"] == "minimax-speech-2.8-turbo" and body["voice_setting"]["voice_id"] == "ttv-voice-2"


async def test_minimax_design_failure_is_terminal_and_never_redesigned(respx_mock):
    p = provider(MiniMaxProvider)
    route = respx_mock.post("https://api.minimax.io/v1/voice_design").mock(
        return_value=httpx.Response(200, json={"base_resp": {"status_code": 1008, "status_msg": "balance"}}))
    task = await p.create_voice_design_task(design("speech-2.8-hd", preview_text=PREVIEW))
    for _ in range(3):
        result = await p.get_voice_task(task.task_id)
        assert result.status == "failed" and result.error == "Voice design failed."
    assert route.call_count == 1


def test_minimax_catalogue_prices_and_lifecycle():
    for model in ("speech-2.8-hd", "minimax-speech-2.8-turbo"):
        limits = limits_for(model, "audio")
        assert limits.supports_voice_design is True and limits.supports_voice_cloning is True
    assert limits_for("speech-01-turbo", "audio").deprecated_on == "2026-12-14"
    assert limits_for("speech-01-turbo", "audio").replacement == "speech-2.8-turbo"
    assert limits_for("speech-2.6-hd", "audio").lifecycle() == "active"
    prices = builtin_prices()
    assert prices["speech-2.8-hd"].per_character == pytest.approx(0.0001)
    assert prices["minimax-speech-2.8-turbo"].per_character == pytest.approx(0.00006)
    assert (prices["speech-02-turbo"].per_clone, prices["speech-02-turbo"].per_design) == (1.5, 3.0)
    assert "speech-01-hd" not in prices


# --------------------------------------------------------------------------- #
# ElevenLabs, OpenAI
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("model,ttv,preview,options", [
    ("eleven_v3", "eleven_ttv_v3", PREVIEW, {}),
    ("eleven_ttv_v3", "eleven_ttv_v3", PREVIEW, {}),
    ("eleven_ttv_v3", "eleven_ttv_v3", None,
     {"models": {"voice_design": ["eleven_multilingual_ttv_v2", "eleven_ttv_v3"]}}),
    ("eleven_multilingual_v2", "eleven_multilingual_ttv_v2", None, {}),
    ("eleven_multilingual_v2", "eleven_ttv_v3", None, {"voice_design_model": "eleven_ttv_v3"}),
    ("eleven_multilingual_v2", "eleven_ttv_v3", None,
     {"models": {"audio": ["eleven_multilingual_v2"], "voice_design": ["eleven_ttv_v3"]}}),
    ("eleven_multilingual_v2", "eleven_multilingual_ttv_v2", None,
     {"models": {"audio": ["eleven_multilingual_v2"], "voice_design": ["eleven_ttv_v3", "eleven_multilingual_ttv_v2"]}}),
    ("eleven_v3", "custom-design", PREVIEW, {"voice_design_model": "old-pin",
     "models": {"audio": ["eleven_v3"], "voice_design": ["custom-design", "second-design"]}}),
])
async def test_elevenlabs_design_saves_the_first_preview(respx_mock, model, ttv, preview, options):
    p = provider(ElevenLabsProvider, **options)
    designed = respx_mock.post("https://api.elevenlabs.io/v1/text-to-voice/design").mock(
        return_value=httpx.Response(200, json={"text": PREVIEW, "previews": [
            {"audio_base_64": base64.b64encode(MP3).decode(), "generated_voice_id": "gen-1",
             "media_type": "audio/mpeg", "duration_secs": 3.5, "language": "en"},
            {"audio_base_64": "", "generated_voice_id": "gen-2", "media_type": "audio/mpeg", "duration_secs": 1,
             "language": "en"},
        ]}))
    created = respx_mock.post("https://api.elevenlabs.io/v1/text-to-voice").mock(
        return_value=httpx.Response(200, json={"voice_id": "library-voice"}))
    parameters = {"preview_text": preview} if preview else {}
    task = await p.create_voice_design_task(design(model, **parameters))
    result = await p.get_voice_task(task.task_id)
    assert result.status == "succeeded", result.error
    body = json.loads(designed.calls[0].request.content)
    assert body == {"voice_description": DESCRIPTION, "model_id": ttv,
                    **({"text": preview} if preview else {"auto_generate_text": True})}
    assert designed.calls[0].request.headers["xi-api-key"] == "provider-secret"
    assert json.loads(created.calls[0].request.content) == {
        "voice_name": "Narrator", "voice_description": DESCRIPTION, "generated_voice_id": "gen-1"}
    assert result.native_voice_id == "library-voice" and not result.verification_required
    assert result.preview.duration_seconds == 3.5
    assert base64.b64decode(result.preview.uri.partition(",")[2]) == MP3
    assert result.usage.input_characters == len(PREVIEW)


@pytest.mark.parametrize("request_", [
    lambda: design("eleven_v3", description="too short"),
    lambda: design("eleven_v3", preview_text="Too short a preview."),
    lambda: design("eleven_v3", language="en"),
    lambda: clone("eleven_v3", {"type": "audio", "uri": "data:audio/wav;base64,cw==", "transcript": "Hello."}),
    lambda: clone("eleven_v3", normalize_volume=True),
    lambda: clone("eleven_v3", preview_text="Hello there."),
])
def test_elevenlabs_preflight_rejects_unsupported_design_and_clone_controls(request_):
    request = request_()
    assert provider(ElevenLabsProvider).audio_request_error(request, request.model)


def test_openai_cloning_takes_none_of_the_new_controls():
    p = provider(OpenAIProvider, voice_cloning_enabled=True)
    consent = {"granted": True, "recording_uri": "data:audio/wav;base64,Yw==", "language": "en"}
    for parameters in ({"preview_text": "Hi."}, {"language": "en"}, {"normalize_volume": True}):
        request = from_voice_request(VoiceCloneRequest(
            model="gpt-4o-mini-tts", input=[{"type": "audio", "uri": "data:audio/wav;base64,cw=="}],
            parameters={"name": "x", **parameters}, consent=consent))
        assert p.audio_request_error(request, request.model)
    assert not isinstance(p, SpeechDesignMixin)
    assert limits_for("gpt-4o-mini-tts", "audio").supports_voice_design is False


def test_preview_audio_names_its_container():
    assert preview_audio(MP3).mime_type == "audio/mpeg"
    assert preview_audio(b"RIFF\x00\x00\x00\x00WAVEfmt ").mime_type == "audio/wav"
    assert preview_audio(b"OggS....", "application/octet-stream").mime_type == "audio/ogg"
    assert preview_audio(b"x", "audio/wav; codecs=1").mime_type == "audio/wav"


# --------------------------------------------------------------------------- #
# Prices and configuration
# --------------------------------------------------------------------------- #


def test_design_estimates_need_their_own_price():
    limits = ModelLimits(modality="audio")
    assert estimate_cost(ModelPrice(per_character=0.1, per_clone=2), modality="audio", limits=limits,
                         voice_design=True) is None
    assert estimate_cost(ModelPrice(per_character=0.1, per_design=3), modality="audio", limits=limits,
                         voice_design=True) == 3
    price = ModelPrice.from_mapping({"per_design": 0.5})
    assert price.priced and price.to_public_dict()["per_design"] == 0.5


def test_tts_and_voice_design_env_names(monkeypatch):
    for name in list(__import__("os").environ):
        if name.startswith(("MINIMAX_", "OPENAI_", "ELEVENLABS_", "AZURE_", "SPEECH_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("MINIMAX_TTS_API_KEY", "tts-key")
    monkeypatch.setenv("MINIMAX_TTS_BASE_URL", "https://agg.example/v1")
    monkeypatch.setenv("MINIMAX_TTS_MODEL", "minimax-speech-2.8-turbo")
    monkeypatch.setenv("MINIMAX_VOICE_DESIGN_API_KEY", "design-key")
    monkeypatch.setenv("MINIMAX_VOICE_DESIGN_BASE_URL", "https://agg.example/v1")
    monkeypatch.setenv("MINIMAX_VOICE_DESIGN_MODEL", "minimax-voice-design")
    backend = next(b for b in Settings._from_legacy_env().backends if b.name == "minimax-audio")
    assert (backend.api_key, backend.base_url) == ("tts-key", "https://agg.example/v1")
    assert backend.extra["audio_model"] == "minimax-speech-2.8-turbo"
    assert backend.extra["voice_design_api_key"] == "design-key"
    assert backend.extra["voice_design_model"] == "minimax-voice-design"
    # The same key twice is not stored twice; a design key alone still makes the speech backend.
    monkeypatch.setenv("MINIMAX_VOICE_DESIGN_API_KEY", "tts-key")
    assert "voice_design_api_key" not in next(
        b for b in Settings._from_legacy_env().backends if b.name == "minimax-audio").extra
    for name in ("MINIMAX_TTS_API_KEY", "MINIMAX_TTS_BASE_URL"):
        monkeypatch.delenv(name)
    only_design = next(b for b in Settings._from_legacy_env().backends if b.name == "minimax-audio")
    assert (only_design.api_key, only_design.base_url) == ("tts-key", "https://agg.example/v1")


# --------------------------------------------------------------------------- #
# REST, MCP, routing
# --------------------------------------------------------------------------- #


class FakeVoices(SpeechDesignMixin, SpeechTaskMixin):
    name = "fake_voices"
    audio_models = ["fake-tts", "fake-tts-bound"]
    default_voice = "preset-default"

    def __init__(self, backend):
        super().__init__(backend)
        self.designs, self.spoken = [], []

    async def _synthesize(self, request):
        self.spoken.append((request.model, request.native_voice_id))
        return [inline_audio(b"audio", "mp3")], AudioUsage(input_characters=len(request.text))

    async def _clone(self, request):
        return "private-clone", False

    async def _design(self, request):
        self.designs.append(request)
        bound = request.model if request.model == "fake-tts-bound" else None
        return CreatedVoice(f"private-design-{len(self.designs)}", preview=preview_audio(MP3), voice_model=bound,
                            usage=AudioUsage(input_characters=len(request.parameters.preview_text or "")))


class CloneOnly(SpeechTaskMixin):
    name = "clone_only"
    audio_models = ["clone-tts"]
    default_voice = "preset-default"

    async def _synthesize(self, request):
        return [inline_audio(b"audio", "mp3")], AudioUsage()

    async def _clone(self, request):
        return "x", False


@pytest.fixture
def voices_app(monkeypatch):
    from mm_gateway import registry
    for name, cls in (("fake_voices", FakeVoices), ("clone_only", CloneOnly)):
        monkeypatch.setitem(registry._PROVIDER_CLASSES, name, cls.__name__)
        monkeypatch.setitem(sys.modules, f"mm_gateway.providers.{name}", types.SimpleNamespace(**{cls.__name__: cls}))
    catalog = {model: {"modality": "audio", "supports_voice_cloning": True, "supports_voice_design": True,
                       "price": {"per_character": 0.001, "per_design": 0.3}}
               for model in ("fake-tts", "fake-tts-bound")}
    catalog["clone-tts"] = {"modality": "audio", "supports_voice_cloning": True, "supports_voice_design": False}
    return create_app(Settings(
        backends=[BackendConfig(name="voices", type="fake_voices", api_key="a"),
                  BackendConfig(name="clones", type="clone_only", api_key="b")],
        keys=[KeyConfig(id="alice", key="alice-token"), KeyConfig(id="bob", key="bob-token")],
        poll_interval=0.001, mcp_enabled=True, catalog_models=catalog,
    ))


def design_body(**parameters):
    return {"input": [{"type": "text", "text": DESCRIPTION}],
            "parameters": {"name": "Narrator", "preview_text": PREVIEW, **parameters}, "metadata": {"job": 7}}


async def finished(client, location):
    for _ in range(200):
        response = await client.get(location)
        response.raise_for_status()
        if response.json()["status"] in {"succeeded", "failed"}:
            return response
        await asyncio.sleep(0.002)
    raise AssertionError("task did not finish")


async def test_design_a_voice_then_speak_with_it(voices_app):
    app = voices_app
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway",
        headers={"authorization": "Bearer alice-token"},
    ) as client:
        estimate = await client.post("/v1/voices/designs/estimate", json={**design_body(), "model": "fake-tts"})
        assert estimate.status_code == 200 and estimate.json()["estimated_cost"] == pytest.approx(0.3)
        created = await client.post("/v1/voices/designs", json={**design_body(), "model": "fake-tts"},
                                    headers={"idempotency-key": "design-1"})
        assert created.status_code == 202, created.text
        assert created.json()["kind"] == "designed" and created.json()["id"].startswith("voice_")
        voice = (await finished(client, created.headers["location"])).json()
        assert voice["status"] == "succeeded" and voice["kind"] == "designed" and voice["metadata"] == {"job": 7}
        assert voice["preview"]["mime_type"] == "audio/mpeg" and "private-design" not in json.dumps(voice)
        assert voice["usage"]["cost"] == pytest.approx(0.3)
        replay = await client.post("/v1/voices/designs", json={**design_body(), "model": "fake-tts"},
                                   headers={"idempotency-key": "design-1"})
        assert replay.headers["idempotency-replayed"] == "true" and replay.json() == created.json()
        listed = {v["id"]: v for v in (await client.get("/v1/voices")).json()["data"]}
        assert listed[voice["id"]]["kind"] == "designed" and "preview" not in listed[voice["id"]]
        spoken = await client.post("/v1/audio", json={"model": "fake-tts", "input": [{"type": "text", "text": "hi"}],
                                                      "parameters": {"voice": voice["id"]}})
        assert (await finished(client, spoken.headers["location"])).json()["status"] == "succeeded"
        provider = app.state.registry.audio_provider("voices")
        assert provider.spoken == [("fake-tts", "private-design-1")] and len(provider.designs) == 1
        bob = {"authorization": "Bearer bob-token"}
        assert (await client.get(created.headers["location"], headers=bob)).status_code == 403


async def test_design_routes_only_to_backends_that_design(voices_app):
    app = voices_app
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway",
        headers={"authorization": "Bearer alice-token"},
    ) as client:
        auto = await client.post("/v1/voices/designs/estimate", json=design_body())
        admissible = {c["model"] for c in auto.json()["candidates"] if c["admissible"]}
        assert admissible <= {"fake-tts", "fake-tts-bound"} and "clone-tts" not in admissible
        pinned = await client.post("/v1/voices/designs", json={**design_body(), "model": "clone-tts"})
        assert pinned.status_code in {400, 422}, pinned.text


async def test_a_voice_bound_to_one_model_speaks_only_through_it(voices_app):
    app = voices_app
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway",
        headers={"authorization": "Bearer alice-token"},
    ) as client:
        created = await client.post("/v1/voices/designs", json={**design_body(), "model": "fake-tts-bound"})
        voice = (await finished(client, created.headers["location"])).json()
        speech = {"input": [{"type": "text", "text": "hi"}], "parameters": {"voice": voice["id"]}}
        other = await client.post("/v1/audio", json={**speech, "model": "fake-tts"})
        assert other.status_code in {400, 422}, other.text
        auto = await client.post("/v1/audio", json=speech)
        assert auto.status_code == 202 and auto.json()["model"] == "fake-tts-bound"


async def test_mcp_designs_a_voice_and_estimates_it(voices_app):
    app = voices_app
    async with _client(app, "alice-token") as session:
        made = await session.call_tool("design_voice", {
            "input": [{"type": "text", "text": DESCRIPTION}], "model": "fake-tts",
            "parameters": {"name": "Narrator", "preview_text": PREVIEW}, "idempotency_key": "mcp-design"})
        voice = json.loads(made.content[0].text)
        assert voice["kind"] == "designed" and voice["id"].startswith("voice_")
        estimate = await session.call_tool("estimate_cost", {
            "modality": "voice_design", "model": "fake-tts", "input": [{"type": "text", "text": DESCRIPTION}],
            "parameters": {"name": "Narrator", "preview_text": PREVIEW}})
        assert json.loads(estimate.content[0].text)["estimated_cost"] == pytest.approx(0.3)


# --------------------------------------------------------------------------- #
# Gemini 3.8 TTS (Google) and Model Studio (DashScope)
# --------------------------------------------------------------------------- #


def _wav(frames: bytes = b"\x00\x00" * 2400, rate: int = 24000) -> bytes:
    import io
    import wave
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(frames)
    return buffer.getvalue()


def _google():
    from mm_gateway.providers.google import GoogleProvider
    return provider(GoogleProvider)


async def test_gemini_speech_uses_interactions_with_style_voice_and_language(respx_mock):
    from tests.test_providers_audio import speech
    p = _google()
    route = respx_mock.post("https://generativelanguage.googleapis.com/v1beta/interactions").mock(
        return_value=httpx.Response(200, json={"steps": [
            {"type": "user_input", "content": [{"type": "text", "text": "hello"}]},
            {"type": "model_output", "content": [{"type": "audio", "mime_type": "audio/wav",
                                                  "data": base64.b64encode(_wav()).decode()}]},
        ]}))
    request = speech("gemini-3.8-flash-tts", instructions="warm and slow", language="en-GB")
    task = await p.create_audio_task(request)
    result = await p.get_audio_task(task.task_id)
    assert result.status == "succeeded", result.error
    sent = route.calls[0].request
    assert sent.headers["x-goog-api-key"] == "provider-secret" and "authorization" not in sent.headers
    assert json.loads(sent.content) == {
        "model": "gemini-3.8-flash-tts",
        "input": [{"type": "user_input", "content": [{"type": "text", "text": "hello", "annotations": [
            {"type": "speech_metadata", "style": "warm and slow"}]}]}],
        "response_format": {"type": "audio", "mime_type": "audio/wav"},
        "generation_config": {"speech_config": [{"voice": "Kore", "language": "en-GB"}]},
    }
    output = result.outputs[0]
    assert output.mime_type == "audio/wav" and output.sample_rate_hz == 24000 and output.duration_seconds == 0.1


async def test_gemini_raw_pcm_and_a_designed_voice(respx_mock):
    from tests.test_providers_audio import speech
    p = provider(__import__("mm_gateway.providers.google", fromlist=["GoogleProvider"]).GoogleProvider,
                 audio_base_url="https://proxy.example/v1beta")
    route = respx_mock.post("https://proxy.example/v1beta/interactions").mock(return_value=httpx.Response(200, json={
        "steps": [{"type": "model_output", "content": [{"type": "audio", "mime_type": "audio/l16",
                                                        "data": base64.b64encode(b"\x01\x00" * 1600).decode()}]}]}))
    request = speech("gemini-3.8-flash-lite-tts", file_format="pcm", sample_rate_hz=16000)
    request.native_voice_id = "voice_abc"
    task = await p.create_audio_task(request)
    result = await p.get_audio_task(task.task_id)
    assert result.status == "succeeded", result.error
    body = json.loads(route.calls[0].request.content)
    assert body["response_format"] == {"type": "audio", "mime_type": "audio/l16", "sample_rate": 16000}
    assert body["generation_config"] == {"speech_config": [{"voice": "voice_abc"}]}
    assert result.outputs[0].mime_type == "audio/pcm" and result.outputs[0].duration_seconds == 0.1


async def test_gemini_designs_a_stored_prompted_voice(respx_mock):
    p = _google()
    route = respx_mock.post("https://generativelanguage.googleapis.com/v1beta/voices").mock(
        return_value=httpx.Response(200, json={"id": "voice_123", "type": "prompted",
                                               "sample_audio": {"mime_type": "audio/wav",
                                                                "data": base64.b64encode(_wav()).decode()}}))
    task = await p.create_voice_design_task(design("gemini-3.8-flash-tts", language="en-GB"))
    result = await p.get_voice_task(task.task_id)
    assert result.status == "succeeded", result.error
    assert json.loads(route.calls[0].request.content) == {"store": True, "voice": {
        "type": "prompted", "display_name": "Narrator", "prompted": {"input": DESCRIPTION}, "language_code": "en-GB"}}
    assert result.native_voice_id == "voice_123" and result.voice_model is None
    assert result.preview.mime_type == "audio/wav"


@pytest.mark.parametrize("request_", [
    lambda: design("gemini-3.8-flash-tts", preview_text=PREVIEW),
    lambda: __import__("tests.test_providers_audio", fromlist=["speech"]).speech("gemini-3.8-flash-tts",
                                                                                 file_format="mp3"),
    lambda: __import__("tests.test_providers_audio", fromlist=["speech"]).speech("gemini-3.8-flash-tts", speed=1.2),
    lambda: __import__("tests.test_providers_audio", fromlist=["speech"]).speech("gemini-3.8-flash-tts",
                                                                                 delivery="remote"),
    lambda: clone("gemini-3.8-flash-tts"),
])
def test_gemini_preflight(request_):
    request = request_()
    assert _google().audio_request_error(request, request.model)


def _dashscope(**extra):
    from mm_gateway.providers.dashscope import DashScopeProvider
    return provider(DashScopeProvider, **extra)


@pytest.mark.parametrize("delivery", ["inline", "remote"])
async def test_dashscope_speech_returns_or_downloads_the_audio_url(respx_mock, delivery):
    from tests.test_providers_audio import speech
    p = _dashscope()
    route = respx_mock.post("https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer").mock(
        return_value=httpx.Response(200, json={"output": {"audio": {"url": "https://oss.example/out.mp3"},
                                                          "finish_reason": "stop"}, "usage": {"characters": 5}}))
    download = respx_mock.get("https://oss.example/out.mp3").mock(return_value=httpx.Response(200, content=MP3))
    task = await p.create_audio_task(speech("qwen-audio-3.1-tts-flash", delivery=delivery, speed=1.25, seed=7,
                                            language="fr", instructions="Speak gently."))
    result = await p.get_audio_task(task.task_id)
    assert result.status == "succeeded", result.error
    assert route.calls[0].request.headers["authorization"] == "Bearer provider-secret"
    assert json.loads(route.calls[0].request.content) == {"model": "qwen-audio-3.1-tts-flash", "input": {
        "text": "hello", "voice": "longanhuan_v3.1", "format": "mp3", "rate": 1.25, "seed": 7,
        "language_hints": ["fr"], "instruction": "Speak gently."}}
    if delivery == "remote":
        assert result.outputs[0].uri == "https://oss.example/out.mp3" and not download.called
    else:
        assert base64.b64decode(result.outputs[0].uri.partition(",")[2]) == MP3
        assert "authorization" not in download.calls[0].request.headers
    assert result.usage.input_characters == 5


@pytest.mark.parametrize("model", ["cosyvoice-v3.5-plus", "voice-enrollment"])
async def test_dashscope_design_binds_the_voice_to_its_model(respx_mock, model):
    p = _dashscope(audio_base_url="https://ws-1.cn-beijing.maas.aliyuncs.com")
    p.audio_models = ["cosyvoice-v3.5-plus"]
    route = respx_mock.post("https://ws-1.cn-beijing.maas.aliyuncs.com/api/v1/services/audio/tts/customization").mock(
        return_value=httpx.Response(200, json={"output": {
            "voice_id": "cosyvoice-v3.5-plus-vd-gateway-1", "target_model": "cosyvoice-v3.5-plus",
            "preview_audio": {"data": base64.b64encode(_wav()).decode(), "sample_rate": 24000,
                              "response_format": "wav"}}, "usage": {"count": 1}}))
    task = await p.create_voice_design_task(design(model, preview_text="Good evening and welcome.", language="en-US"))
    result = await p.get_voice_task(task.task_id)
    assert result.status == "succeeded", result.error
    assert json.loads(route.calls[0].request.content) == {
        "model": "voice-enrollment",
        "input": {"action": "create_voice", "target_model": "cosyvoice-v3.5-plus", "voice_prompt": DESCRIPTION,
                  "preview_text": "Good evening and welcome.", "prefix": "gateway", "language_hints": ["en"]},
        "parameters": {"sample_rate": 24000, "response_format": "wav"},
    }
    assert result.native_voice_id == "cosyvoice-v3.5-plus-vd-gateway-1"
    assert result.voice_model == "cosyvoice-v3.5-plus"
    assert result.preview.mime_type == "audio/wav" and result.preview.sample_rate_hz == 24000


@pytest.mark.parametrize("request_", [
    lambda: design("qwen-audio-3.1-tts-plus"),
    lambda: design("qwen-audio-3.1-tts-plus", preview_text="Too short."),
    lambda: design("qwen-audio-3.1-tts-plus", preview_text="Good evening and welcome.", language="fr"),
    lambda: design("qwen-audio-3.1-tts-plus", description="x" * 501, preview_text="Good evening and welcome."),
    lambda: __import__("tests.test_providers_audio", fromlist=["speech"]).speech("cosyvoice-v3.5-flash"),
    lambda: __import__("tests.test_providers_audio", fromlist=["speech"]).speech("qwen-audio-3.1-tts-plus",
                                                                                 file_format="flac"),
    lambda: __import__("tests.test_providers_audio", fromlist=["speech"]).speech("qwen-audio-3.1-tts-plus",
                                                                                 bitrate_kbps=64),
    lambda: __import__("tests.test_providers_audio", fromlist=["speech"]).speech("qwen-audio-3.1-tts-plus",
                                                                                 seed=70000),
    lambda: clone("qwen-audio-3.1-tts-plus"),
])
def test_dashscope_preflight(request_):
    request = request_()
    assert _dashscope().audio_request_error(request, request.model)


def test_new_speech_backends_and_catalogue():
    from mm_gateway.registry import Registry
    registry = Registry(Settings(backends=[BackendConfig(name="g", type="google", api_key="k"),
                                           BackendConfig(name="d", type="dashscope", api_key="k")]))
    assert registry.resolve("gateway-audio-gemini", modality="audio")[1] == "gemini-3.8-flash-tts"
    assert registry.resolve("gateway-audio-qwen", modality="audio")[1] == "qwen-audio-3.1-tts-flash"
    for model in ("gemini-3.8-flash-lite-tts", "cosyvoice-v3-flash", "qwen-audio-3.0-tts-plus"):
        limits = limits_for(model, "audio")
        assert limits.supports_voice_design is True and limits.supports_voice_cloning is False
