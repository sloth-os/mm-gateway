"""Word timings, and the limits that tell clients which speech controls a model takes."""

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

from mm_gateway.config import BackendConfig, KeyConfig, Settings
from mm_gateway.core.base import Provider, VoiceDesignProvider
from mm_gateway.models.limits import limits_for
from mm_gateway.providers import _speech_minimax
from mm_gateway.providers._speech import SpeechAudioTaskMixin, inline_audio, spoken_words
from mm_gateway.providers.azure import AzureProvider
from mm_gateway.providers.dashscope import DashScopeProvider
from mm_gateway.providers.elevenlabs import ElevenLabsProvider
from mm_gateway.providers.fish import FishAudioProvider
from mm_gateway.providers.google import GoogleProvider
from mm_gateway.providers.minimax import MiniMaxProvider
from mm_gateway.providers.openai import OpenAIProvider
from mm_gateway.schemas.api import AudioRequest, VoiceDesignRequest
from mm_gateway.schemas.audio import AudioUsage
from mm_gateway.server.app import create_app
from mm_gateway.translators.rest import from_audio_request, from_voice_design_request

SPEECH_PROVIDERS = (AzureProvider, DashScopeProvider, ElevenLabsProvider, FishAudioProvider, GoogleProvider,
                    MiniMaxProvider, OpenAIProvider)
# MiniMax's answer for "Hi, Rosie.\nTake mine." as measured on 2026-12-22: tokens are parts of words, marks and
# spaces; the line break has no token, and only the offsets show it.
TOKENS = [("Hi", 0, 2), (",", 2, 3), (" ", 3, 4), ("Ro", 4, 6), ("s", 6, 7), ("ie", 7, 9), (".", 9, 10),
          ("Take", 11, 15), (" ", 15, 16), ("mine", 16, 20), (".", 20, 21)]
SUBTITLES = [{"text": "Hi, Rosie.Take mine.", "time_begin": 0.0, "time_end": 1100.0, "timestamped_words": [
    {"word": word, "word_begin": begin, "word_end": end, "time_begin": 42.666666666666664 + 100 * i,
     "time_end": 42.666666666666664 + 100 * (i + 1)} for i, (word, begin, end) in enumerate(TOKENS)]}]
SUBTITLE_URL = "https://speechres.example/tts.titles?auth_key=signed"


def provider(cls, **extra):
    instance = cls.__new__(cls)
    Provider.__init__(instance, BackendConfig(name=cls.name, type=cls.name, api_key="provider-secret", extra=extra))
    return instance


def speech(model, text="hello", **parameters):
    return from_audio_request(AudioRequest(model=model, input=[{"type": "text", "text": text}], parameters=parameters))


async def spoken(p, request):
    return await p.get_audio_task((await p.create_audio_task(request)).task_id)


def words(output):
    return [(w.text, w.start_seconds, w.end_seconds) for w in output.words]


def test_words_are_the_runs_between_white_space():
    assert spoken_words([]) == [] and spoken_words([(" \n", 0, 1)]) == []
    timed = spoken_words([(c, i / 10, (i + 1) / 10) for i, c in enumerate(" It's here,\tnow!")])
    assert [w.text for w in timed] == ["It's", "here,", "now!"]
    assert (timed[0].start_seconds, timed[0].end_seconds) == (0.1, 0.5)
    # A provider's token may hold several words, and a line without spaces is one.
    assert [w.text for w in spoken_words([("a b", 0, 1), ("c", 1, 2)])] == ["a", "bc"]
    assert [w.text for w in spoken_words([(c, 0, 1) for c in "你好，罗西。"])] == ["你好，罗西。"]
    with pytest.raises(ValueError, match="finite"):
        spoken_words([("a", float("nan"), 1)])


@pytest.mark.parametrize("file_format", ["mp3", "wav"])
async def test_elevenlabs_times_words_from_its_character_alignment(respx_mock, file_format):
    text = "Hi, Rosie."
    audio = b"\x00\x00\x01\x00" if file_format == "wav" else b"mp3-bytes"
    route = respx_mock.post("https://api.elevenlabs.io/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb/with-timestamps").mock(
        return_value=httpx.Response(200, json={
            "audio_base64": base64.b64encode(audio).decode(),
            "alignment": {"characters": list(text),
                          "character_start_times_seconds": [i / 10 for i in range(len(text))],
                          "character_end_times_seconds": [(i + 1) / 10 for i in range(len(text))]},
            "normalized_alignment": None}))
    task = await spoken(provider(ElevenLabsProvider),
                        speech("eleven_v3", text, timestamps="word", file_format=file_format, seed=4))
    assert task.status == "succeeded", task.error
    # The same request as speech without timings, to the endpoint that returns them.
    assert json.loads(route.calls[0].request.content) == {"model_id": "eleven_v3", "text": text, "seed": 4}
    assert route.calls[0].request.url.params["output_format"] == ("pcm_44100" if file_format == "wav"
                                                                 else "mp3_44100_128")
    assert words(task.outputs[0]) == [("Hi,", 0.0, 0.3), ("Rosie.", 0.4, 1.0)]
    blob = base64.b64decode(task.outputs[0].uri.partition(",")[2])
    if file_format == "wav":
        with wave.open(io.BytesIO(blob)) as reader:
            assert reader.readframes(2) == audio
    else:
        assert blob == audio


@pytest.mark.parametrize("delivery", ["inline", "remote"])
async def test_minimax_times_words_from_its_subtitle_file(respx_mock, monkeypatch, delivery):
    fetched = []

    async def fetch(uri, *, max_bytes, proxy_url=None, label="Media"):
        fetched.append((uri, max_bytes, proxy_url))
        return json.dumps(SUBTITLES).encode(), "application/octet-stream"
    monkeypatch.setattr(_speech_minimax, "fetch_media", fetch)
    route = respx_mock.post("https://api.minimax.io/v1/t2a_v2").mock(return_value=httpx.Response(200, json={
        "data": {"audio": "https://cdn.example/a.mp3" if delivery == "remote" else b"audio".hex(), "status": 2,
                 "subtitle_file": SUBTITLE_URL},
        "extra_info": {"audio_length": 1200}, "base_resp": {"status_code": 0}}))
    task = await spoken(provider(MiniMaxProvider, outbound_proxy="http://proxy:3128"),
                        speech("speech-2.8-hd", "Hi, Rosie.\nTake mine.", timestamps="word", delivery=delivery))
    assert task.status == "succeeded", task.error
    body = json.loads(route.calls[0].request.content)
    assert body["subtitle_enable"] is True and body["subtitle_type"] == "word"
    assert fetched == [(SUBTITLE_URL, 8 * 1024 * 1024, "http://proxy:3128")]
    assert words(task.outputs[0]) == [("Hi,", 0.043, 0.243), ("Rosie.", 0.343, 0.743), ("Take", 0.743, 0.843),
                                      ("mine.", 0.943, 1.143)]


async def test_timings_are_asked_for_only_when_wanted(respx_mock):
    eleven = respx_mock.post("https://api.elevenlabs.io/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb").mock(
        return_value=httpx.Response(200, content=b"mp3"))
    minimax = respx_mock.post("https://api.minimax.io/v1/t2a_v2").mock(return_value=httpx.Response(200, json={
        "data": {"audio": b"audio".hex(), "status": 2, "subtitle_file": SUBTITLE_URL}}))
    first = await spoken(provider(ElevenLabsProvider), speech("eleven_v3"))
    second = await spoken(provider(MiniMaxProvider), speech("speech-2.8-hd"))
    assert eleven.called and "subtitle_enable" not in json.loads(minimax.calls[0].request.content)
    assert first.outputs[0].words is None and second.outputs[0].words is None


@pytest.mark.parametrize("alignment", [
    None, {}, {"characters": ["h"], "character_start_times_seconds": [], "character_end_times_seconds": []},
    {"characters": ["h"], "character_start_times_seconds": ["soon"], "character_end_times_seconds": [1]},
])
async def test_speech_without_usable_timings_still_succeeds(respx_mock, alignment):
    respx_mock.post("https://api.elevenlabs.io/v1/text-to-speech/JBFqnCBsd6RMkjVDRZzb/with-timestamps").mock(
        return_value=httpx.Response(200, json={"audio_base64": "bXAz", "alignment": alignment}))
    task = await spoken(provider(ElevenLabsProvider), speech("eleven_v3", timestamps="word"))
    assert task.status == "succeeded" and task.outputs[0].words is None
    assert task.outputs[0].uri == "data:audio/mpeg;base64,bXAz"


@pytest.mark.parametrize("subtitles", [None, b"not json", b"[]", b'[{"timestamped_words": [{"word": "Hi"}]}]',
                                       httpx.ConnectError("refused")])
async def test_minimax_speech_survives_a_lost_subtitle_file(respx_mock, monkeypatch, subtitles):
    async def fetch(uri, **_):
        if isinstance(subtitles, Exception):
            raise subtitles
        return subtitles, "application/octet-stream"
    monkeypatch.setattr(_speech_minimax, "fetch_media", fetch)
    route = respx_mock.post("https://api.minimax.io/v1/t2a_v2").mock(return_value=httpx.Response(200, json={
        "data": {"audio": b"audio".hex(), "status": 2, **({"subtitle_file": SUBTITLE_URL} if subtitles else {})}}))
    task = await spoken(provider(MiniMaxProvider), speech("speech-2.8-hd", timestamps="word"))
    assert task.status == "succeeded" and task.outputs[0].words is None
    # Speech is paid for once: it is never made again for its timings.
    assert route.call_count == 1


# --------------------------------------------------------------------------- #
# What a model takes
# --------------------------------------------------------------------------- #


def catalogued():
    return [(cls, model) for cls in SPEECH_PROVIDERS for model in cls.audio_models]


@pytest.mark.parametrize("cls,model", catalogued(), ids=lambda value: getattr(value, "__name__", value))
def test_the_published_limits_are_what_the_adapter_accepts(cls, model):
    """A client that sends only what the limits declare is never refused, and nothing it could use is hidden."""
    p, limits = provider(cls, voice_presets={"narrator": "native"}), limits_for(model, "audio")
    base = {"voice": "narrator"}
    assert p.audio_request_error(speech(model, **base), model) is None

    def accepts(**parameters):
        return p.audio_request_error(speech(model, **base, **parameters), model) is None
    assert accepts(seed=65535) is limits.supports_seed
    assert accepts(instructions="Speak warmly.") is limits.supports_instructions
    assert accepts(timestamps="word") is limits.supports_word_timestamps
    # Azure takes a locale and nothing shorter, so it declares nothing about ISO codes.
    assert accepts(language="fr") is bool(limits.supports_language)
    for code in limits.supported_languages:
        assert accepts(language=code), code
    if limits.supported_languages:
        assert not accepts(language="xx")
    assert limits.supports_voice_design is isinstance(p, VoiceDesignProvider)
    if limits.supports_voice_design:
        def designs(**parameters):
            request = from_voice_design_request(VoiceDesignRequest(
                model=model, input=[{"type": "text", "text": "A calm, warm adult narrator."}],
                parameters={"name": "Narrator", **parameters}))
            return p.audio_request_error(request, model) is None
        # 100 to 150 characters suit every provider that reads a preview; the others write their own.
        assert designs(preview_text="a" * 100) is designs(preview_text="a" * 150) is limits.supports_preview_text
        assert designs() or limits.supports_preview_text


class TimedSpeech(SpeechAudioTaskMixin):
    name = "timed_speech"
    audio_models = ["plain-tts", "timed-tts"]
    default_voice = "preset"

    async def _synthesize(self, request):
        timed = request.parameters.timestamps == "word"
        output = inline_audio(b"audio", "mp3", words=spoken_words([("Hi", 0, 0.5)]) if timed else None)
        return [output], AudioUsage(input_characters=len(request.text))


async def test_speech_with_timings_routes_to_a_model_that_has_them(monkeypatch):
    from mm_gateway import registry
    monkeypatch.setitem(registry._PROVIDER_CLASSES, "timed_speech", "TimedSpeech")
    monkeypatch.setitem(sys.modules, "mm_gateway.providers.timed_speech",
                        types.SimpleNamespace(TimedSpeech=TimedSpeech))
    lacks = {"supports_seed": False, "supports_language": False, "supports_word_timestamps": False}
    app = create_app(Settings(
        backends=[BackendConfig(name="speech", type="timed_speech", api_key="a")],
        keys=[KeyConfig(id="alice", key="alice-token")], poll_interval=0.001,
        catalog_models={"plain-tts": {"modality": "audio", **lacks},
                        "timed-tts": {"modality": "audio", **{name: True for name in lacks}}},
    ))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway",
        headers={"authorization": "Bearer alice-token"},
    ) as client:
        limits = {m["id"]: m["limits"] for m in (await client.get("/v1/models/limits?modality=audio")).json()["data"]}
        assert limits["plain-tts"].items() >= lacks.items() and limits["timed-tts"]["supports_seed"] is True

        def body(model=None, **parameters):
            return {"input": [{"type": "text", "text": "Hi"}], "parameters": parameters,
                    **({"model": model} if model else {})}
        assert (await client.post("/v1/audio", json=body())).json()["model"] == "plain-tts"
        for wanted in ({"timestamps": "word"}, {"seed": 1}, {"language": "fr"}):
            made = await client.post("/v1/audio", json=body(**wanted))
            assert made.status_code == 202 and made.json()["model"] == "timed-tts", wanted
            refused = await client.post("/v1/audio", json=body("plain-tts", **wanted))
            assert refused.status_code in {400, 422}, wanted
        assert (await client.post("/v1/audio", json=body(timestamps="sentence"))).status_code == 422

        made = await client.post("/v1/audio", json=body(timestamps="word"))
        for _ in range(200):
            done = (await client.get(made.headers["location"])).json()
            if done["status"] == "succeeded":
                break
            await asyncio.sleep(0.002)
        assert done["outputs"][0]["words"] == [{"text": "Hi", "start_seconds": 0.0, "end_seconds": 0.5}]
