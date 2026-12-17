"""Fish Audio through its official SDK: speech, voice models and voice design, against mocked documented responses."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import wave
from datetime import date

import httpx
import ormsgpack
import pytest

from mm_gateway.config import BackendConfig, KeyConfig, Settings
from mm_gateway.core.exceptions import ValidationError
from mm_gateway.models.limits import ModelLimits
from mm_gateway.models.pricing import ModelPrice, builtin_prices, estimate_cost
from mm_gateway.providers.fish import FishAudioProvider
from mm_gateway.registry import Registry
from mm_gateway.schemas.api import AudioRequest, VoiceCloneRequest, VoiceDesignRequest
from mm_gateway.translators.rest import from_audio_request, from_voice_design_request, from_voice_request

API = "https://api.fish.audio"
SAMPLE = "data:audio/wav;base64," + base64.b64encode(b"RIFF-sample").decode()


def fish(**extra) -> FishAudioProvider:
    return FishAudioProvider(BackendConfig(name="fish", type="fish", api_key="fish-secret", extra=extra))


def speech(model="s3-pro", text="hello", **parameters):
    return from_audio_request(AudioRequest(model=model, input=[{"type": "text", "text": text}], parameters=parameters))


def clone(model="s3-pro", *, samples=(SAMPLE,), transcripts=None, consent=None, **parameters):
    parts = [{"type": "audio", "uri": uri} for uri in samples]
    for part, transcript in zip(parts, transcripts or (), strict=False):
        if transcript:
            part["transcript"] = transcript
    return from_voice_request(VoiceCloneRequest(
        model=model, input=parts, parameters={"name": "Speaker", **parameters},
        consent={"granted": True, **(consent or {})},
    ))


def design(model="s3-pro", description="A calm, warm narrator with a light British accent.", **parameters):
    return from_voice_design_request(VoiceDesignRequest(
        model=model, input=[{"type": "text", "text": description}], parameters={"name": "Narrator", **parameters},
    ))


def voice_model(state="trained", voice_id="fishvoice1"):
    """A ``POST /model`` / ``GET /model/{id}`` body as the API documents it."""
    return {"_id": voice_id, "type": "tts", "title": "Speaker", "description": "", "cover_image": "",
            "train_mode": "fast", "state": state, "tags": [], "samples": [], "languages": [],
            "created_at": "2026-12-14T00:00:00Z", "updated_at": "2026-12-14T00:00:00Z",
            "visibility": "private", "like_count": 0, "mark_count": 0, "shared_count": 0, "task_count": 0,
            "author": {"_id": "author", "nickname": "gateway", "avatar": ""}}


def wav_bytes(rate=24000, frames=2400, *, declared=None):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\x01\x00" * frames)
    blob = bytearray(buffer.getvalue())
    if declared is not None:
        # A streamed WAV whose header was written before the audio was: placeholder RIFF and data sizes.
        struct.pack_into("<I", blob, 4, declared)
        struct.pack_into("<I", blob, 40, declared)
    return bytes(blob)


def multipart_fields(request: httpx.Request) -> dict[str, list[bytes]]:
    boundary = request.headers["content-type"].split("boundary=", 1)[1].encode()
    fields: dict[str, list[bytes]] = {}
    for part in request.content.split(b"--" + boundary)[1:-1]:
        head, _, value = part.strip(b"\r\n").partition(b"\r\n\r\n")
        name = head.split(b'name="', 1)[1].split(b'"', 1)[0].decode()
        fields.setdefault(name, []).append(value)
    return fields


async def test_speech_runs_once_through_the_sdk_with_the_model_header_and_default_voice(respx_mock):
    route = respx_mock.post(f"{API}/v1/tts").mock(return_value=httpx.Response(200, content=b"ID3-mp3-audio"))
    provider = fish()
    task = await provider.create_audio_task(speech())
    assert task.status == "pending" and not route.called
    results = await asyncio.gather(provider.get_audio_task(task.task_id), provider.get_audio_task(task.task_id))
    assert route.call_count == 1 and all(result.status == "succeeded" for result in results)
    request = route.calls[0].request
    assert request.headers["model"] == "s3-pro" and request.headers["authorization"] == "Bearer fish-secret"
    assert request.headers["content-type"] == "application/msgpack"
    body = ormsgpack.unpackb(request.content)
    # The default voice is the model's own: no reference_id, no references.
    assert body["text"] == "hello" and body["format"] == "mp3" and "reference_id" not in body
    assert not body.get("references") and "prosody" not in body and "language" not in body
    output = results[0].outputs[0]
    assert output.mime_type == "audio/mpeg" and output.sample_rate_hz == 44100 and output.channels == 1
    assert base64.b64decode(output.uri.partition(",")[2]) == b"ID3-mp3-audio"
    assert results[0].usage.input_characters == 5


async def test_speech_controls_voice_presets_and_owned_voices(respx_mock):
    route = respx_mock.post(f"{API}/v1/tts").mock(return_value=httpx.Response(200, content=b"OggS-opus"))
    provider = fish(voice_presets={"narrator": "802e3bc2b27e49c2995d23ef70e6ac89"}, latency="normal")
    preset = await provider.create_audio_task(speech("drama-3", voice="narrator", file_format="opus", bitrate_kbps=32,
                                                     speed=1.25, language="es-MX"))
    assert (await provider.get_audio_task(preset.task_id)).status == "succeeded"
    owned = speech("s2.1-pro", file_format="mp3", sample_rate_hz=32000, bitrate_kbps=192)
    owned.native_voice_id = "privatevoice"
    task = await provider.create_audio_task(owned)
    result = await provider.get_audio_task(task.task_id)
    assert result.status == "succeeded" and result.outputs[0].sample_rate_hz == 32000
    first, second = (ormsgpack.unpackb(call.request.content) for call in route.calls)
    assert route.calls[0].request.headers["model"] == "drama-3"
    assert first["reference_id"] == "802e3bc2b27e49c2995d23ef70e6ac89" and first["format"] == "opus"
    # The SDK sends the Opus bitrate in bps.
    assert first["opus_bitrate"] == 32000 and first["prosody"]["speed"] == 1.25 and first["language"] == "es-MX"
    assert first["latency"] == "normal"
    assert route.calls[1].request.headers["model"] == "s2.1-pro"
    assert second["reference_id"] == "privatevoice" and second["sample_rate"] == 32000 and second["mp3_bitrate"] == 192


@pytest.mark.parametrize("declared", [None, 0, 0xFFFFFFFF])
async def test_wav_carries_rate_and_duration_and_a_streamed_header_is_completed(respx_mock, declared):
    respx_mock.post(f"{API}/v1/tts").mock(return_value=httpx.Response(200, content=wav_bytes(declared=declared)))
    provider = fish()
    task = await provider.create_audio_task(speech(file_format="wav", sample_rate_hz=24000))
    result = await provider.get_audio_task(task.task_id)
    assert result.status == "succeeded", result.error
    output = result.outputs[0]
    assert output.mime_type == "audio/wav" and output.sample_rate_hz == 24000 and output.channels == 1
    assert output.duration_seconds == result.usage.duration_seconds == 0.1
    with wave.open(io.BytesIO(base64.b64decode(output.uri.partition(",")[2]))) as audio:
        assert audio.getnframes() == 2400 and audio.getframerate() == 24000


async def test_pcm_duration_follows_the_sample_rate(respx_mock):
    respx_mock.post(f"{API}/v1/tts").mock(return_value=httpx.Response(200, content=b"\x00\x00" * 8000))
    provider = fish()
    task = await provider.create_audio_task(speech(file_format="pcm", sample_rate_hz=16000))
    output = (await provider.get_audio_task(task.task_id)).outputs[0]
    assert output.mime_type == "audio/pcm" and output.duration_seconds == 0.5 and output.sample_rate_hz == 16000


@pytest.mark.parametrize("parameters", [
    {"instructions": "whisper"},
    {"seed": 7},
    {"delivery": "remote"},
    {"file_format": "flac"},
    {"file_format": "aac"},
    {"file_format": "wav", "sample_rate_hz": 22050},
    {"file_format": "mp3", "sample_rate_hz": 48000},
    {"file_format": "opus", "sample_rate_hz": 24000},
    {"file_format": "wav", "bitrate_kbps": 128},
    {"file_format": "mp3", "bitrate_kbps": 96},
    {"file_format": "opus", "bitrate_kbps": 128},
    {"speed": 2.5},
    {"speed": 0.25},
    {"voice": "unknown-preset"},
])
async def test_unsupported_speech_controls_are_rejected_before_any_upstream_call(respx_mock, parameters):
    with pytest.raises(ValidationError):
        await fish().create_audio_task(speech(**parameters))
    assert respx_mock.calls.call_count == 0


async def test_an_upstream_error_fails_the_task_once_and_is_never_resynthesized(respx_mock):
    route = respx_mock.post(f"{API}/v1/tts").mock(return_value=httpx.Response(
        402, json={"status": 402, "message": "No API credit"}))
    provider = fish()
    task = await provider.create_audio_task(speech())
    for _ in range(3):
        result = await provider.get_audio_task(task.task_id)
        assert result.status == "failed" and result.error == "Speech generation failed."
    assert route.call_count == 1


async def test_clone_uploads_every_recording_with_transcripts_and_one_enhancement_switch(respx_mock):
    route = respx_mock.post(f"{API}/model").mock(return_value=httpx.Response(201, json=voice_model()))
    second = "data:audio/mpeg;base64," + base64.b64encode(b"ID3-second").decode()
    provider = fish(__account_id="team")
    task = await provider.create_voice_task(clone(samples=(SAMPLE, second), transcripts=("One.", "Two."),
                                                  description="Studio narrator", remove_background_noise=False,
                                                  normalize_volume=False))
    result = await provider.get_voice_task(task.task_id)
    assert result.status == "succeeded" and result.native_voice_id == "fishvoice1" and result.account_id == "team"
    assert result.verification_required is False and result.voice_model is None
    fields = multipart_fields(route.calls[0].request)
    assert fields["voices"] == [b"RIFF-sample", b"ID3-second"] and fields["texts"] == [b"One.", b"Two."]
    assert fields["title"] == [b"Speaker"] and fields["description"] == [b"Studio narrator"]
    assert fields["visibility"] == [b"private"] and fields["type"] == [b"tts"] and fields["train_mode"] == [b"fast"]
    assert fields["enhance_audio_quality"] == [b"false"]
    assert route.calls[0].request.headers["authorization"] == "Bearer fish-secret"


async def test_a_voice_still_training_keeps_running_until_the_monitor_sees_it_trained(respx_mock):
    create = respx_mock.post(f"{API}/model").mock(return_value=httpx.Response(201, json=voice_model("training")))
    states = iter(["training", "trained"])
    observe = respx_mock.get(f"{API}/model/fishvoice1").mock(
        side_effect=lambda request: httpx.Response(200, json=voice_model(next(states))))
    provider = fish()
    task = await provider.create_voice_task(clone())
    first = await provider.get_voice_task(task.task_id)
    # Training is not a verification the client has to complete.
    assert first.status == "running" and first.verification_required is False and first.completed_at is None
    assert (await provider.get_voice_task(task.task_id)).status == "running"
    done = await provider.get_voice_task(task.task_id)
    assert done.status == "succeeded" and done.completed_at is not None
    await provider.get_voice_task(task.task_id)
    assert create.call_count == 1 and observe.call_count == 2
    # Readiness is read with the speech key, which can always read a voice model (tts:write).
    assert observe.calls[0].request.headers["authorization"] == "Bearer fish-secret"


async def test_training_that_fails_or_never_ends_fails_the_clone(respx_mock, monkeypatch):
    respx_mock.post(f"{API}/model").mock(return_value=httpx.Response(201, json=voice_model("created")))
    respx_mock.get(f"{API}/model/fishvoice1").mock(return_value=httpx.Response(200, json=voice_model("failed")))
    provider = fish()
    task = await provider.create_voice_task(clone())
    assert (await provider.get_voice_task(task.task_id)).status == "running"
    failed = await provider.get_voice_task(task.task_id)
    assert failed.status == "failed" and failed.error == "Voice cloning failed." and failed.completed_at

    respx_mock.get(f"{API}/model/fishvoice1").mock(return_value=httpx.Response(200, json=voice_model("training")))
    monkeypatch.setattr(FishAudioProvider, "voice_ready_timeout", -1.0)
    slow = await provider.create_voice_task(clone())
    assert (await provider.get_voice_task(slow.task_id)).status == "running"
    assert (await provider.get_voice_task(slow.task_id)).status == "failed"


async def test_a_voice_model_rejected_at_creation_fails_the_clone(respx_mock):
    respx_mock.post(f"{API}/model").mock(return_value=httpx.Response(201, json=voice_model("failed")))
    provider = fish()
    task = await provider.create_voice_task(clone())
    assert (await provider.get_voice_task(task.task_id)).status == "failed"


@pytest.mark.parametrize("request_factory", [
    lambda: clone(consent={"recording_uri": SAMPLE, "language": "en"}),
    lambda: clone(samples=(SAMPLE, SAMPLE), transcripts=("Only one.",)),
    lambda: clone(language="en"),
    lambda: clone(preview_text="Hello there."),
    lambda: clone(remove_background_noise=True, normalize_volume=False),
])
async def test_unsupported_clone_requests_are_rejected_before_any_upload(respx_mock, request_factory):
    with pytest.raises(ValidationError):
        await fish().create_voice_task(request_factory())
    assert respx_mock.calls.call_count == 0


async def test_a_prompt_clip_is_rejected():
    request = from_voice_request(VoiceCloneRequest(
        input=[{"type": "audio", "uri": SAMPLE},
               {"type": "audio", "uri": SAMPLE, "role": "prompt", "transcript": "Hi."}],
        parameters={"name": "Speaker"}, consent={"granted": True}, model="s3-pro",
    ))
    assert fish().audio_request_error(request, "s3-pro")


async def test_a_recording_in_an_unsupported_format_fails_before_upload(respx_mock):
    route = respx_mock.post(f"{API}/model").mock(return_value=httpx.Response(201, json=voice_model()))
    provider = fish()
    flac = "data:audio/flac;base64," + base64.b64encode(b"fLaC-sample").decode()
    task = await provider.create_voice_task(clone(samples=(flac,)))
    assert (await provider.get_voice_task(task.task_id)).status == "failed"
    assert not route.called


@pytest.mark.parametrize("signature", [None, "sig-123"])
async def test_design_saves_one_candidate_as_a_voice_model_with_its_preview(respx_mock, signature):
    preview = wav_bytes(44100, 4410)
    candidate = {"id": "cand-1", "index": 0, "audio_base64": base64.b64encode(preview).decode(),
                 "sample_rate": 44100, "duration_ms": 100, "text": "Welcome to the gateway.", "language": "en"}
    if signature:
        candidate["signature"] = signature
    designed = respx_mock.post(f"{API}/v1/voice-design").mock(
        return_value=httpx.Response(200, json={"candidates": [candidate]}))
    saved = respx_mock.post(f"{API}/model").mock(return_value=httpx.Response(201, json=voice_model()))
    provider = fish()
    task = await provider.create_voice_design_task(design(preview_text="Welcome to the gateway.", language="en"))
    assert task.kind == "designed" and not designed.called
    result = await provider.get_voice_task(task.task_id)
    assert result.status == "succeeded" and result.native_voice_id == "fishvoice1" and result.kind == "designed"
    request = designed.calls[0].request
    assert request.headers["model"] == "voice-design-1" and request.headers["authorization"] == "Bearer fish-secret"
    assert json.loads(request.content) == {"instruction": "A calm, warm narrator with a light British accent.",
                                           "n": 1, "reference_text": "Welcome to the gateway.", "language": "en"}
    fields = multipart_fields(saved.calls[0].request)
    assert fields["voices"] == [preview] and fields["texts"] == [b"Welcome to the gateway."]
    assert fields["title"] == [b"Narrator"] and fields["enhance_audio_quality"] == [b"false"]
    assert fields.get("voice_design_signatures") == ([signature.encode()] if signature else None)
    assert result.preview.mime_type == "audio/wav" and result.preview.sample_rate_hz == 44100
    assert result.preview.duration_seconds == 0.1
    assert base64.b64decode(result.preview.uri.partition(",")[2]) == preview


async def test_design_uses_its_own_key_endpoint_and_model_name(respx_mock):
    candidate = {"id": "c", "index": 0, "audio_base64": base64.b64encode(wav_bytes()).decode(),
                 "sample_rate": 24000, "duration_ms": 100}
    designed = respx_mock.post("https://design.example/v1/voice-design").mock(
        return_value=httpx.Response(200, json={"candidates": [candidate]}))
    saved = respx_mock.post("https://design.example/model").mock(
        return_value=httpx.Response(201, json=voice_model("training")))
    observed = respx_mock.get(f"{API}/model/fishvoice1").mock(return_value=httpx.Response(200, json=voice_model()))
    provider = fish(voice_design_api_key="design-secret", voice_design_base_url="https://design.example/",
                    voice_design_model="voice-design-2")
    task = await provider.create_voice_design_task(design())
    assert (await provider.get_voice_task(task.task_id)).status == "running"
    assert (await provider.get_voice_task(task.task_id)).status == "succeeded"
    assert designed.calls[0].request.headers["model"] == "voice-design-2"
    assert json.loads(designed.calls[0].request.content) == {
        "instruction": "A calm, warm narrator with a light British accent.", "n": 1}
    assert saved.calls[0].request.headers["authorization"] == "Bearer design-secret"
    # Without preview text the API's own reading is transcribed by ASR: no texts are sent.
    assert "texts" not in multipart_fields(saved.calls[0].request)
    assert observed.calls[0].request.headers["authorization"] == "Bearer fish-secret"


async def test_a_design_with_no_candidate_fails_without_saving_a_voice(respx_mock):
    respx_mock.post(f"{API}/v1/voice-design").mock(return_value=httpx.Response(200, json={"candidates": []}))
    provider = fish()
    task = await provider.create_voice_design_task(design())
    result = await provider.get_voice_task(task.task_id)
    assert result.status == "failed" and result.error == "Voice design failed."


@pytest.mark.parametrize("request_factory", [
    lambda: design(preview_text="x" * 151),
    lambda: design(description="x" * 2001),
])
async def test_design_limits_are_checked_before_any_call(respx_mock, request_factory):
    with pytest.raises(ValidationError):
        await fish().create_voice_design_task(request_factory())
    assert respx_mock.calls.call_count == 0


def test_configuration_needs_a_key_and_a_known_latency():
    from mm_gateway.core.exceptions import ProviderNotConfiguredError
    with pytest.raises(ProviderNotConfiguredError):
        FishAudioProvider(BackendConfig(name="fish", type="fish"))
    with pytest.raises(ValueError):
        fish(latency="fastest")


async def test_endpoint_override_and_outbound_proxy_reach_the_sdk_client(respx_mock):
    route = respx_mock.post("https://fish-proxy.example/v1/tts").mock(return_value=httpx.Response(200, content=b"a"))
    provider = fish(audio_base_url="https://fish-proxy.example", outbound_proxy="http://proxy.internal:3128")
    task = await provider.create_audio_task(speech())
    assert (await provider.get_audio_task(task.task_id)).status == "succeeded" and route.called
    http = provider._client._client_wrapper.client
    assert http.timeout.read == 240.0
    assert any("proxy.internal" in str(getattr(getattr(mount, "_pool", None), "_proxy_url", ""))
               for mount in http._mounts.values() if mount is not None)


@pytest.mark.parametrize("names", [
    {"FISH_AUDIO_API_KEY": "audio-key"},
    {"FISH_TTS_API_KEY": "audio-key"},
    {"FISH_API_KEY": "audio-key"},
])
def test_env_names_make_a_fish_audio_backend(monkeypatch, names):
    for name, value in names.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FISH_AUDIO_MODEL", "s3-pro-free")
    monkeypatch.setenv("FISH_VOICE_DESIGN_API_KEY", "design-key")
    settings = Settings._from_legacy_env()
    backend = next(b for b in settings.backends if b.type == "fish")
    assert backend.name == "fish-audio" and backend.api_key == "audio-key"
    assert backend.extra["audio_only"] is True and backend.extra["audio_model"] == "s3-pro-free"
    assert backend.extra["voice_design_api_key"] == "design-key"
    registry = Registry(Settings(backends=[backend]))
    assert registry.models_of("fish-audio", "audio")[-1] == "s3-pro-free"


def test_catalogue_routing_and_lifecycle():
    registry = Registry(Settings(backends=[BackendConfig(name="fish", type="fish", api_key="k")],
                                 keys=[KeyConfig(id="key", key="")]))
    assert registry.resolve("gateway-audio-fish", modality="audio")[1:] == ("s3-pro", "fish")
    # The free tier is not served unless an operator asks for it.
    assert "s3-pro-free" not in registry.models_of("fish", "audio")
    s1 = registry.catalog.limits_for("s1", "audio")
    assert s1.lifecycle(date(2026, 12, 14)) == "deprecated" and s1.lifecycle(date(2026, 12, 31)) == "retired"
    assert s1.replacement == "s3-pro"
    limits = registry.catalog.public_limits("s3-pro", "audio")
    assert limits["supports_voice_cloning"] and limits["supports_voice_design"]
    assert limits["price"]["per_utf8_byte"] == pytest.approx(15e-6)


def test_speech_priced_by_utf8_bytes_and_voices_by_design_request():
    prices = builtin_prices()
    limits = ModelLimits(modality="audio")
    # Three characters of Chinese are nine UTF-8 bytes; Fish Audio bills the bytes.
    assert estimate_cost(prices["s3-pro"], modality="audio", limits=limits, input_characters=3,
                         input_bytes=9) == pytest.approx(9 * 15e-6)
    assert estimate_cost(prices["drama-3"], modality="audio", limits=limits, input_characters=1000,
                         input_bytes=1000) == pytest.approx(0.05)
    assert estimate_cost(prices["s3-pro"], modality="audio", limits=limits, input_characters=3) is None
    assert estimate_cost(prices["s3-pro"], modality="audio", limits=limits, voice_clone=True) == 0
    assert estimate_cost(prices["s3-pro"], modality="audio", limits=limits, voice_design=True) == 0.01
    assert prices["s3-pro-free"].per_utf8_byte == 0
    assert ModelPrice.from_mapping({"per_utf8_byte": 0.00002}).to_public_dict() == {
        "currency": "USD", "per_utf8_byte": 0.00002}


async def test_estimates_count_the_bytes_of_the_text():
    from mm_gateway.server.app import create_app
    app = create_app(Settings(backends=[BackendConfig(name="fish", type="fish", api_key="k")],
                              keys=[KeyConfig(id="key", key="")]))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway",
    ) as client:
        estimate = await client.post("/v1/audio/estimate", json={
            "model": "s3-pro", "input": [{"type": "text", "text": "你好"}]})
        assert estimate.status_code == 200, estimate.text
        assert estimate.json()["estimated_cost"] == pytest.approx(6 * 15e-6)


async def test_a_malformed_candidate_is_refused_before_a_voice_model_is_saved(respx_mock):
    respx_mock.post(f"{API}/v1/voice-design").mock(return_value=httpx.Response(200, json={"candidates": [
        {"id": "c", "index": 0, "audio_base64": "not base64!", "sample_rate": 44100, "duration_ms": 100}]}))
    saved = respx_mock.post(f"{API}/model").mock(return_value=httpx.Response(201, json=voice_model()))
    provider = fish()
    task = await provider.create_voice_design_task(design())
    assert (await provider.get_voice_task(task.task_id)).status == "failed"
    assert not saved.called


async def finished(client, location):
    for _ in range(500):
        response = await client.get(location)
        response.raise_for_status()
        if response.json()["status"] in {"succeeded", "failed"}:
            return response.json()
        await asyncio.sleep(0.002)
    raise AssertionError("task did not finish")


async def test_the_gateway_speaks_clones_and_designs_with_fish_audio(respx_mock):
    from mm_gateway.server.app import create_app

    tts = respx_mock.post(f"{API}/v1/tts").mock(return_value=httpx.Response(200, content=b"ID3-audio"))
    states = iter(["training", "trained"])
    respx_mock.post(f"{API}/model").mock(return_value=httpx.Response(201, json=voice_model("training")))
    respx_mock.get(f"{API}/model/fishvoice1").mock(
        side_effect=lambda request: httpx.Response(200, json=voice_model(next(states, "trained"))))
    respx_mock.post(f"{API}/v1/voice-design").mock(return_value=httpx.Response(200, json={"candidates": [
        {"id": "c", "index": 0, "audio_base64": base64.b64encode(wav_bytes()).decode(),
         "sample_rate": 24000, "duration_ms": 100}]}))
    app = create_app(Settings(backends=[BackendConfig(name="fish-audio", type="fish", api_key="fish-secret")],
                              keys=[KeyConfig(id="key", key="gateway-token")], poll_interval=0.001))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway",
        headers={"authorization": "Bearer gateway-token"},
    ) as client:
        models = {model["id"] for model in (await client.get("/v1/models")).json()["data"]}
        assert {"gateway-audio-fish", "s3-pro", "drama-3"} <= models and "s3-pro-free" not in models
        spoken = await client.post("/v1/audio", json={"model": "gateway-audio-fish",
                                                      "input": [{"type": "text", "text": "Hello from Fish."}]})
        assert spoken.status_code == 202, spoken.text
        audio = await finished(client, spoken.headers["location"])
        assert audio["status"] == "succeeded" and audio["outputs"][0]["mime_type"] == "audio/mpeg"
        assert audio["usage"]["cost"] == pytest.approx(16 * 15e-6)

        cloned = await client.post("/v1/voices", json={
            "model": "s3-pro", "input": [{"type": "audio", "uri": SAMPLE}],
            "parameters": {"name": "Speaker"}, "consent": {"granted": True}})
        assert cloned.status_code == 202, cloned.text
        voice = await finished(client, cloned.headers["location"])
        assert voice["status"] == "succeeded" and voice["verification_required"] is False
        assert "fishvoice1" not in json.dumps(voice)

        designed = await client.post("/v1/voices/designs", json={
            "model": "drama-3", "input": [{"type": "text", "text": "A gravelly old sea captain."}],
            "parameters": {"name": "Captain", "preview_text": "Hold fast, the storm is coming."}})
        assert designed.status_code == 202, designed.text
        captain = await finished(client, designed.headers["location"])
        assert captain["status"] == "succeeded" and captain["kind"] == "designed"
        assert captain["preview"]["mime_type"] == "audio/wav" and captain["usage"]["cost"] == pytest.approx(0.01)

        again = await client.post("/v1/audio", json={"model": "s2.1-pro", "input": [{"type": "text", "text": "Ahoy."}],
                                                     "parameters": {"voice": captain["id"]}})
        assert (await finished(client, again.headers["location"]))["status"] == "succeeded"
    assert ormsgpack.unpackb(tts.calls[-1].request.content)["reference_id"] == "fishvoice1"
    assert tts.calls[-1].request.headers["model"] == "s2.1-pro" and tts.call_count == 2
