"""Documented speech-to-text wire contracts of every adapter, against mocked responses (no live calls)."""

from __future__ import annotations

import base64
import io
import json
import wave
from types import SimpleNamespace

import httpx
import ormsgpack
import pytest

from mm_gateway.config import BackendConfig
from mm_gateway.core.base import Provider
from mm_gateway.core.exceptions import ValidationError
from mm_gateway.providers.azure import AzureProvider
from mm_gateway.providers.dashscope import DashScopeProvider
from mm_gateway.providers.elevenlabs import ElevenLabsProvider
from mm_gateway.providers.fish import FishAudioProvider
from mm_gateway.providers.google import GoogleProvider
from mm_gateway.providers.minimax import MiniMaxProvider
from mm_gateway.providers.openai import OpenAIProvider
from mm_gateway.providers.openrouter import OpenRouterProvider
from mm_gateway.providers.vertex import VertexProvider
from mm_gateway.providers.volcengine import VolcengineProvider
from mm_gateway.providers.xai import XAIProvider
from mm_gateway.schemas.api import TranscriptionRequest
from mm_gateway.translators.rest import from_transcription_request


def wav_bytes(seconds: float = 2.0, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(rate * seconds))
    return buffer.getvalue()


WAV = wav_bytes()
WAV_URI = "data:audio/wav;base64," + base64.b64encode(WAV).decode()
REMOTE = "https://media.example.test/calls/call-0142.mp3"


def provider(cls, api_key="provider-secret", base_url=None, **extra):
    """An adapter without its SDK clients: transcription uses its own REST transport."""
    instance = cls.__new__(cls)
    Provider.__init__(instance, BackendConfig(name=cls.name, type=cls.name, api_key=api_key, base_url=base_url,
                                              extra=extra))
    return instance


def stt(model, uri=WAV_URI, **parameters):
    return from_transcription_request(TranscriptionRequest(
        model=model, input=[{"type": "audio", "uri": uri}], parameters=parameters))


async def run(p, request):
    task = await p.create_transcription_task(request)
    assert task.status == "pending"
    return await p.get_transcription_task(task.task_id)


def form(request: httpx.Request) -> dict[str, list[str]]:
    """A multipart request's text fields (files are reported by their file name)."""
    boundary = request.headers["content-type"].split("boundary=", 1)[1].encode()
    fields: dict[str, list[str]] = {}
    for part in request.content.split(b"--" + boundary):
        head, _, body = part.partition(b"\r\n\r\n")
        if b"name=" not in head:
            continue
        name = head.split(b'name="', 1)[1].split(b'"', 1)[0].decode()
        if b"filename=" in head:
            value = "file:" + head.split(b'filename="', 1)[1].split(b'"', 1)[0].decode()
        else:
            value = body.rstrip(b"\r\n").decode()
        fields.setdefault(name, []).append(value)
    return fields


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #

async def test_openai_gpt_transcribe_sends_languages_keywords_and_prompt(respx_mock):
    route = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").mock(return_value=httpx.Response(
        200, json={"text": "幫我訂一張票。", "languages": [{"code": "zh"}],
                   "usage": {"type": "tokens", "input_tokens": 40, "output_tokens": 9, "total_tokens": 49}}))
    result = await run(provider(OpenAIProvider), stt("gpt-transcribe", language="zh-TW", keyterms=["票"],
                                                     prompt="A travel booking call."))
    assert result.status == "succeeded", result.error
    fields = form(route.calls[0].request)
    assert fields["model"] == ["gpt-transcribe"] and fields["languages[]"] == ["zh-tw"]
    assert fields["keywords[]"] == ["票"] and fields["prompt"] == ["A travel booking call."]
    assert fields["response_format"] == ["json"] and fields["file"] == ["file:recording.wav"]
    assert route.calls[0].request.headers["authorization"] == "Bearer provider-secret"
    output = result.outputs[0]
    assert output.text == "幫我訂一張票。" and output.language == "zh" and output.segments is None
    assert result.usage.input_tokens == 40 and result.usage.input_duration_seconds == 2.0


async def test_openai_whisper_times_segments_and_words(respx_mock):
    route = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").mock(return_value=httpx.Response(
        200, json={"task": "transcribe", "language": "english", "duration": 1.9, "text": "Hello there.",
                   "segments": [{"id": 0, "start": 0.0, "end": 1.9, "text": " Hello there."}],
                   "words": [{"word": "Hello", "start": 0.1, "end": 0.6}, {"word": "there.", "start": 0.7, "end": 1.9}],
                   "usage": {"type": "duration", "seconds": 2}}))
    result = await run(provider(OpenAIProvider), stt("whisper-1", timestamps="word"))
    fields = form(route.calls[0].request)
    assert fields["response_format"] == ["verbose_json"]
    assert fields["timestamp_granularities[]"] == ["segment", "word"]
    output = result.outputs[0]
    assert output.language == "en" and output.duration_seconds == 1.9
    assert [(s.text, s.start_seconds, s.end_seconds) for s in output.segments] == [("Hello there.", 0.0, 1.9)]
    assert [w.text for w in output.words] == ["Hello", "there."]
    assert result.usage.input_duration_seconds == 2


async def test_openai_diarize_model_labels_speakers_and_chunks(respx_mock):
    route = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").mock(return_value=httpx.Response(
        200, json={"task": "transcribe", "duration": 3.0, "text": "Hi. Hello.",
                   "segments": [{"type": "transcript.text.segment", "id": "s0", "start": 0, "end": 1, "text": "Hi.",
                                 "speaker": "A"},
                                {"type": "transcript.text.segment", "id": "s1", "start": 1.2, "end": 3, "text": "Hello.",
                                 "speaker": "B"}]}))
    result = await run(provider(OpenAIProvider), stt("gpt-4o-transcribe-diarize", diarization=True))
    fields = form(route.calls[0].request)
    assert fields["response_format"] == ["diarized_json"] and fields["chunking_strategy"] == ["auto"]
    assert [s.speaker for s in result.outputs[0].segments] == ["speaker_0", "speaker_1"]


@pytest.mark.parametrize("model, parameters, reason", [
    ("gpt-transcribe", {"diarization": True}, "does not label speakers"),
    ("gpt-transcribe", {"timestamps": "segment"}, "does not time segments"),
    ("whisper-1", {"keyterms": ["x"]}, "no key terms"),
    ("gpt-4o-transcribe-diarize", {"timestamps": "word"}, "does not time words"),
    ("gpt-4o-transcribe-diarize", {"prompt": "context"}, "no prompt"),
    ("gpt-4o-transcribe-diarize", {"diarization": True, "max_speakers": 2}, "no speaker count"),
])
async def test_openai_refuses_what_a_model_cannot_do_before_any_call(model, parameters, reason):
    with pytest.raises(ValidationError, match=reason):
        await provider(OpenAIProvider).create_transcription_task(stt(model, **parameters))


def test_openai_refuses_an_inline_recording_over_25_mb():
    request = stt("gpt-transcribe")
    request.audio_bytes = 26 * 1024 * 1024
    assert "25 MB" in provider(OpenAIProvider).transcription_request_error(request, "gpt-transcribe")


async def test_upstream_errors_fail_the_task_once_without_leaking(respx_mock):
    route = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "bad key sk-secret"}}))
    p = provider(OpenAIProvider)
    task = await p.create_transcription_task(stt("gpt-transcribe"))
    first = await p.get_transcription_task(task.task_id)
    again = await p.get_transcription_task(task.task_id)
    assert first.status == again.status == "failed" and route.call_count == 1
    assert first.error == "Transcription failed." and "secret" not in first.model_dump_json()


# --------------------------------------------------------------------------- #
# xAI
# --------------------------------------------------------------------------- #

async def test_xai_uploads_last_and_groups_timed_words(respx_mock):
    route = respx_mock.post("https://api.x.ai/v1/stt").mock(return_value=httpx.Response(200, json={
        "text": "Good morning. Thanks.", "language": "en", "duration": 2.4,
        "words": [{"text": "Good", "start": 0.0, "end": 0.3, "speaker": 0},
                  {"text": "morning.", "start": 0.3, "end": 0.9, "speaker": 0},
                  {"text": "Thanks.", "start": 1.2, "end": 2.4, "speaker": 1}]}))
    result = await run(provider(XAIProvider, base_url="https://api.x.ai/v1"),
                       stt("grok-voice-transcribe-2.0", diarization=True, keyterms=["Grok", "xAI"], language="en"))
    request = route.calls[0].request
    fields = form(request)
    assert fields["diarize"] == ["true"] and fields["keyterm"] == ["Grok", "xAI"] and fields["language"] == ["en"]
    assert list(fields)[-1] == "file"
    segments = result.outputs[0].segments
    assert [(s.text, s.speaker) for s in segments] == [("Good morning.", "speaker_0"), ("Thanks.", "speaker_1")]
    assert result.usage.input_duration_seconds == 2.4


async def test_xai_reads_a_remote_recording_itself(respx_mock):
    route = respx_mock.post("https://api.x.ai/v1/stt").mock(return_value=httpx.Response(
        200, json={"text": "hi", "language": "en", "duration": 1.0}))
    result = await run(provider(XAIProvider), stt("grok-voice-transcribe-2.0", uri=REMOTE))
    assert result.status == "succeeded"
    assert form(route.calls[0].request)["url"] == [REMOTE]


# --------------------------------------------------------------------------- #
# OpenRouter
# --------------------------------------------------------------------------- #

async def test_openrouter_sends_base64_json_and_reports_its_cost(respx_mock):
    route = respx_mock.post("https://openrouter.ai/api/v1/audio/transcriptions").mock(return_value=httpx.Response(
        200, json={"text": "Hello.", "language": "en", "duration": 2.0,
                   "segments": [{"id": 0, "start": 0, "end": 2, "text": "Hello.", "speaker_label": "spk_0"}],
                   "usage": {"seconds": 2, "cost": 0.00015}}))
    result = await run(provider(OpenRouterProvider), stt("openai/whisper-1", timestamps="segment", language="en-GB"))
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "openai/whisper-1" and body["response_format"] == "verbose_json"
    assert body["input_audio"] == {"data": base64.b64encode(WAV).decode(), "format": "wav"}
    assert body["language"] == "en" and body["timestamp_granularities"] == ["segment"]
    assert result.usage.cost == 0.00015 and result.outputs[0].segments[0].text == "Hello."


# --------------------------------------------------------------------------- #
# ElevenLabs
# --------------------------------------------------------------------------- #

async def test_elevenlabs_fetches_urls_itself_and_keeps_only_words(respx_mock):
    route = respx_mock.post("https://api.elevenlabs.io/v1/speech-to-text").mock(return_value=httpx.Response(
        200, json={"language_code": "eng", "language_probability": 0.98, "text": "Hi there.",
                   "audio_duration_secs": 1.5,
                   "words": [{"text": "Hi", "type": "word", "start": 0.0, "end": 0.3, "speaker_id": "speaker_1",
                              "logprob": 0.0},
                             {"text": " ", "type": "spacing", "start": 0.3, "end": 0.35, "logprob": 0.0},
                             {"text": "there.", "type": "word", "start": 0.35, "end": 0.9, "speaker_id": "speaker_1",
                              "logprob": -0.1}]}))
    result = await run(provider(ElevenLabsProvider), stt("scribe_v3", uri=REMOTE, timestamps="word",
                                                         diarization=True, max_speakers=3, keyterms=["Acme"]))
    request = route.calls[0].request
    fields = form(request)
    assert request.headers["xi-api-key"] == "provider-secret" and "authorization" not in request.headers
    assert fields["source_url"] == [REMOTE] and fields["model_id"] == ["scribe_v3"]
    assert fields["diarize"] == ["true"] and fields["num_speakers"] == ["3"] and fields["keyterms"] == ["Acme"]
    assert fields["tag_audio_events"] == ["false"] and fields["timestamps_granularity"] == ["word"]
    output = result.outputs[0]
    assert output.language == "en" and [w.text for w in output.words] == ["Hi", "there."]
    assert output.words[0].confidence == 1.0 and output.segments[0].speaker == "speaker_0"


def test_elevenlabs_takes_key_terms_not_a_prompt():
    p = provider(ElevenLabsProvider)
    assert "not a prompt" in p.transcription_request_error(stt("scribe_v3", prompt="x"), "scribe_v3")


# --------------------------------------------------------------------------- #
# Fish Audio (official SDK)
# --------------------------------------------------------------------------- #

async def test_fish_transcribes_through_the_sdk_with_its_model_header(respx_mock):
    route = respx_mock.post("https://api.fish.audio/v1/asr").mock(return_value=httpx.Response(200, json={
        "text": "<|speaker:0|>Hello there. <|speaker:1|>Hi.", "duration": 2.0, "language": "English",
        "language_code": "en",
        "segments": [{"text": "Hello", "start": 0.0, "end": 0.4}, {"text": "there", "start": 0.4, "end": 0.9},
                     {"text": "Hi", "start": 1.2, "end": 1.6}],
        "speaker_turns": [{"speaker": "speaker:0", "text": "Hello there.", "start": 0.0, "end": 0.9},
                          {"speaker": "speaker:1", "text": "Hi.", "start": 1.2, "end": 1.6}]}))
    p = FishAudioProvider(BackendConfig(name="fish", type="fish", api_key="fish-secret"))
    result = await run(p, stt("transcribe-2-pro", diarization=True, max_speakers=2, timestamps="word",
                              keyterms=["Fish Audio"]))
    request = route.calls[0].request
    assert request.headers["model"] == "transcribe-2-pro"
    body = ormsgpack.unpackb(request.content)
    assert body["audio"] == WAV and body["ignore_timestamps"] is False and body["diarize"] is True
    assert body["max_speakers"] == 2 and body["keyterms"] == ["Fish Audio"] and body["tag_audio_events"] is False
    output = result.outputs[0]
    assert output.text == "Hello there. Hi." and output.language == "en"
    assert [(s.text, s.speaker) for s in output.segments] == [("Hello there.", "speaker_0"), ("Hi.", "speaker_1")]
    assert [w.text for w in output.words] == ["Hello", "there", "Hi"]


async def test_fish_plain_transcript_turns_speakers_off(respx_mock):
    route = respx_mock.post("https://api.fish.audio/v1/asr").mock(return_value=httpx.Response(
        200, json={"text": "Hello.", "duration": 2.0, "segments": []}))
    p = FishAudioProvider(BackendConfig(name="fish", type="fish", api_key="fish-secret"))
    await run(p, stt("transcribe-2-pro"))
    body = ormsgpack.unpackb(route.calls[0].request.content)
    assert body["ignore_timestamps"] is True and body["diarize"] is False


# --------------------------------------------------------------------------- #
# MiniMax
# --------------------------------------------------------------------------- #

async def test_minimax_names_the_language_in_a_header_and_labels_speakers(respx_mock):
    route = respx_mock.post("https://api.minimax.io/v1/speech_to_text").mock(return_value=httpx.Response(200, json={
        "text": "你好。早上好。", "duration": 2.0, "n_speakers": 2, "trace_id": "t",
        "segments": [{"id": 0, "start": 0.1, "end": 0.8, "speaker": "S1", "text": "你好。"},
                     {"id": 1, "start": 1.0, "end": 1.9, "speaker": "S2", "text": "早上好。"}]}))
    result = await run(provider(MiniMaxProvider, base_url="https://api.minimax.io/v1"),
                       stt("asr-1.0", language="zh-HK", diarization=True))
    request = route.calls[0].request
    fields = form(request)
    assert request.headers["language"] == "yue" and fields["response_format"] == ["verbose_json"]
    assert [(s.text, s.speaker) for s in result.outputs[0].segments] == [("你好。", "speaker_0"),
                                                                         ("早上好。", "speaker_1")]


def test_minimax_refuses_long_recordings_and_unknown_languages():
    p = provider(MiniMaxProvider)
    long = stt("asr-1.0")
    long.audio_seconds = 501
    assert "500 seconds" in p.transcription_request_error(long, "asr-1.0")
    assert "language" in p.transcription_request_error(stt("asr-1.0", language="sw"), "asr-1.0")


# --------------------------------------------------------------------------- #
# Gemini API
# --------------------------------------------------------------------------- #

async def test_gemini_transcribe_inline_with_word_times_and_speakers(respx_mock):
    route = respx_mock.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-transcribe-1:generateContent",
    ).mock(return_value=httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [
        {"text": "Hello world.", "audioTranscription": {
            "text": "Hello world.", "speakerLabel": "spk:0", "languageCode": "en",
            "words": [{"word": "Hello", "startOffset": "0.100s", "endOffset": "0.400s"},
                      {"word": "world.", "startOffset": "0.500s", "endOffset": "0.800s"}]}},
        {"text": "Hi!", "audioTranscription": {
            "text": "Hi!", "speakerLabel": "spk:1", "languageCode": "en",
            "words": [{"word": "Hi!", "startOffset": "1s", "endOffset": "1.300s"}]}}]}}],
        "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 8, "totalTokenCount": 58}}))
    result = await run(provider(GoogleProvider, base_url="https://generativelanguage.googleapis.com/v1beta"),
                       stt("gemini-transcribe-1", diarization=True, timestamps="word", language="zh-TW",
                           keyterms=["Gemini"]))
    request = route.calls[0].request
    body = json.loads(request.content)
    assert request.headers["x-goog-api-key"] == "provider-secret"
    assert body["contents"][0]["parts"][0]["inlineData"]["mimeType"] == "audio/wav"
    assert body["generationConfig"]["audioTranscriptionConfig"] == {
        "languageCodes": ["cmn-Hant-TW"], "customVocabulary": ["Gemini"], "wordTimestamp": True, "diarization": True}
    output = result.outputs[0]
    assert output.text == "Hello world.\nHi!" and output.language == "en"
    assert [(s.text, s.start_seconds, s.end_seconds, s.speaker) for s in output.segments] == [
        ("Hello world.", 0.1, 0.8, "speaker_0"), ("Hi!", 1.0, 1.3, "speaker_1")]
    assert result.usage.input_tokens == 50


def test_gemini_labels_speakers_only_in_short_recordings():
    p = provider(GoogleProvider)
    request = stt("gemini-transcribe-1", diarization=True)
    request.audio_seconds = 16 * 60
    assert "15 minutes" in p.transcription_request_error(request, "gemini-transcribe-1")


async def test_gemini_uploads_large_recordings_and_deletes_them(respx_mock, monkeypatch):
    from mm_gateway.providers import _transcription_google as google_stt

    monkeypatch.setattr(google_stt, "_INLINE_BYTES", 10)
    base = "https://generativelanguage.googleapis.com"
    # The more specific route first: a route without a query matches any.
    finish = respx_mock.post(f"{base}/upload/v1beta/files", params={"upload_id": "u1"}).mock(
        return_value=httpx.Response(200, json={"file": {"name": "files/f1", "uri": f"{base}/v1beta/files/f1",
                                                        "mimeType": "audio/wav", "state": "ACTIVE"}}))
    start = respx_mock.post(f"{base}/upload/v1beta/files").mock(return_value=httpx.Response(
        200, headers={"x-goog-upload-url": f"{base}/upload/v1beta/files?upload_id=u1"}, json={}))
    generate = respx_mock.post(f"{base}/v1beta/models/gemini-transcribe-1:generateContent").mock(
        return_value=httpx.Response(200, json={"candidates": [{"content": {"parts": [
            {"audioTranscription": {"text": "Long talk.", "languageCode": "en"}}]}}]}))
    delete = respx_mock.delete(f"{base}/v1beta/files/f1").mock(return_value=httpx.Response(200, json={}))
    result = await run(provider(GoogleProvider), stt("gemini-transcribe-1"))
    assert result.status == "succeeded" and result.outputs[0].text == "Long talk."
    assert start.calls[0].request.headers["x-goog-upload-command"] == "start"
    assert finish.calls[0].request.content == WAV
    part = json.loads(generate.calls[0].request.content)["contents"][0]["parts"][0]
    assert part == {"fileData": {"fileUri": f"{base}/v1beta/files/f1", "mimeType": "audio/wav"}}
    assert delete.called


# --------------------------------------------------------------------------- #
# Azure AI Speech (fast transcription)
# --------------------------------------------------------------------------- #

async def test_azure_fast_transcription_definition_and_phrases(respx_mock):
    route = respx_mock.post("https://eastus.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe").mock(
        return_value=httpx.Response(200, json={
            "durationMilliseconds": 2400,
            "combinedPhrases": [{"text": "Hello. Bye."}],
            "phrases": [{"speaker": 1, "offsetMilliseconds": 80, "durationMilliseconds": 900, "text": "Hello.",
                         "locale": "en-US", "confidence": 0.9,
                         "words": [{"text": "Hello", "offsetMilliseconds": 80, "durationMilliseconds": 500}]},
                        {"speaker": 2, "offsetMilliseconds": 1200, "durationMilliseconds": 1000, "text": "Bye.",
                         "locale": "en-US", "confidence": 0.9,
                         "words": [{"text": "Bye", "offsetMilliseconds": 1200, "durationMilliseconds": 600}]}]}))
    p = provider(AzureProvider, region="eastus")
    result = await run(p, stt("azure-transcribe", language="en", diarization=True, max_speakers=2,
                              keyterms=["Contoso"], timestamps="word"))
    request = route.calls[0].request
    assert request.url.params["api-version"] == "2025-10-15"
    assert request.headers["ocp-apim-subscription-key"] == "provider-secret"
    fields = form(request)
    assert fields["audio"] == ["file:recording.wav"]
    assert json.loads(fields["definition"][0]) == {
        "profanityFilterMode": "None", "locales": ["en-US"], "diarization": {"enabled": True, "maxSpeakers": 2},
        "phraseList": {"phrases": ["Contoso"]}}
    output = result.outputs[0]
    assert output.text == "Hello. Bye." and output.language == "en-US" and output.duration_seconds == 2.4
    assert [(s.text, s.start_seconds, s.end_seconds, s.speaker) for s in output.segments] == [
        ("Hello.", 0.08, 0.98, "speaker_0"), ("Bye.", 1.2, 2.2, "speaker_1")]
    assert [(w.text, w.start_seconds, w.end_seconds) for w in output.words] == [("Hello", 0.08, 0.58),
                                                                               ("Bye", 1.2, 1.8)]


async def test_azure_llm_speech_and_mai_use_enhanced_mode_and_urls(respx_mock):
    route = respx_mock.post("https://speech.example.test/speechtotext/transcriptions:transcribe").mock(
        return_value=httpx.Response(200, json={"durationMilliseconds": 1000, "combinedPhrases": [{"text": "Hi."}],
                                               "phrases": []}))
    p = provider(AzureProvider, base_url="https://speech.example.test/tts/cognitiveservices")
    await run(p, stt("azure-llm-speech", uri=REMOTE, prompt="Output must be in lexical format."))
    await run(p, stt("mai-transcribe-2.5", language="en-GB", timestamps="segment"))
    llm = json.loads(form(route.calls[0].request)["definition"][0])
    assert llm["audioUrl"] == REMOTE and "audio" not in form(route.calls[0].request)
    assert llm["enhancedMode"] == {"enabled": True, "task": "transcribe",
                                   "prompt": ["Output must be in lexical format."]}
    mai = json.loads(form(route.calls[1].request)["definition"][0])
    assert mai["locales"] == ["en"]
    assert mai["enhancedMode"] == {"enabled": True, "model": "MAI-Transcribe-2.5",
                                   "modelOptions": {"timestamps": "segment"}}


# --------------------------------------------------------------------------- #
# Model Studio (DashScope)
# --------------------------------------------------------------------------- #

def _sse(*events) -> str:
    return "".join(f"id:{index}\nevent:result\ndata:{json.dumps(event)}\n\n" for index, event in enumerate(events))


async def test_dashscope_short_recording_keeps_every_finished_sentence(respx_mock):
    words_1 = [{"begin_time": 100, "end_time": 400, "text": "Please", "punctuation": ""},
               {"begin_time": 400, "end_time": 700, "text": " Kel", "punctuation": ""},
               {"begin_time": 700, "end_time": 900, "text": "ira", "punctuation": ". "}]
    words_2 = [{"begin_time": 1000, "end_time": 1500, "text": "你", "punctuation": ""},
               {"begin_time": 1500, "end_time": 1800, "text": "好", "punctuation": "。"}]
    stream = _sse(
        {"output": {"sentence": {"sentence_id": 1, "begin_time": 100, "end_time": None, "text": "Please",
                                 "sentence_end": False, "words": words_1[:1]}, "text": "Please"}},
        {"output": {"sentence": {"sentence_id": 1, "begin_time": 100, "end_time": 900, "text": "Please Kelira. ",
                                 "sentence_end": True, "words": words_1}, "text": "Please Kelira. "}},
        {"output": {"sentence": {"sentence_id": 2, "begin_time": 1000, "end_time": 1800, "text": "你好。",
                                 "sentence_end": True, "words": words_2}, "text": "Please Kelira. 你好。"},
         "usage": {"duration": 2, "input_tokens": 60, "output_tokens": 10, "total_tokens": 70}},
    )
    route = respx_mock.post(
        "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
    ).mock(return_value=httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"}))
    p = provider(DashScopeProvider, base_url="https://dashscope-intl.aliyuncs.com")
    result = await run(p, stt("qwen-audio-3.1-asr-flash", timestamps="word", keyterms=["Kelira"],
                              prompt="The project manager is named Kelira.", language="en"))
    request = route.calls[0].request
    assert request.headers["x-dashscope-sse"] == "enable"
    body = json.loads(request.content)
    messages = body["input"]["messages"]
    assert messages[0] == {"role": "user", "content": [{"type": "input_text",
                                                        "text": "The project manager is named Kelira."}]}
    assert messages[-1]["content"][0]["input_audio"]["data"].startswith("data:audio/wav;base64,")
    assert body["parameters"] == {"format": "wav", "language_hints": ["en"], "vocabulary": {"Kelira": 4}}
    output = result.outputs[0]
    assert output.text == "Please Kelira. 你好。"
    assert [(s.text, s.start_seconds, s.end_seconds) for s in output.segments] == [
        ("Please Kelira.", 0.1, 0.9), ("你好。", 1.0, 1.8)]
    assert [w.text for w in output.words] == ["Please", "Kelira.", "你", "好。"]
    assert result.usage.input_duration_seconds == 2 and result.usage.input_tokens == 60


async def test_dashscope_long_recording_is_queued_polled_and_read(respx_mock):
    base = "https://dashscope.aliyuncs.com/api/v1"
    submit = respx_mock.post(f"{base}/services/audio/asr/transcription").mock(return_value=httpx.Response(
        200, json={"output": {"task_id": "task-1", "task_status": "PENDING"}, "request_id": "r"}))
    poll = respx_mock.get(f"{base}/tasks/task-1").mock(side_effect=[
        httpx.Response(200, json={"output": {"task_id": "task-1", "task_status": "RUNNING"}}),
        httpx.Response(200, json={"output": {"task_id": "task-1", "task_status": "SUCCEEDED", "results": [
            {"file_url": REMOTE, "subtask_status": "SUCCEEDED",
             "transcription_url": "https://result.example.test/r.json?Signature=s"}]}}),
    ])
    respx_mock.get("https://result.example.test/r.json?Signature=s").mock(return_value=httpx.Response(200, json={
        "properties": {"original_duration_in_milliseconds": 3640},
        "transcripts": [{"channel_id": 0, "text": "Send the report.", "sentences": [
            {"begin_time": 120, "end_time": 3600, "text": "Send the report.", "speaker_id": 0,
             "words": [{"begin_time": 120, "end_time": 500, "text": "Send", "punctuation": ""},
                       {"begin_time": 500, "end_time": 900, "text": "the", "punctuation": ""},
                       {"begin_time": 900, "end_time": 3600, "text": "report", "punctuation": "."}]}]}]}))
    p = provider(DashScopeProvider)
    task = await p.create_transcription_task(stt("fun-asr", uri=REMOTE, diarization=True, max_speakers=3,
                                                 timestamps="word"))
    running = await p.get_transcription_task(task.task_id)
    assert running.status == "running" and submit.call_count == 1 and poll.call_count == 0
    assert (await p.get_transcription_task(task.task_id)).status == "running"
    done = await p.get_transcription_task(task.task_id)
    assert done.status == "succeeded", done.error
    request = submit.calls[0].request
    assert request.headers["x-dashscope-async"] == "enable"
    body = json.loads(request.content)
    assert body["input"] == {"file_urls": [REMOTE]}
    assert body["parameters"] == {"channel_id": [0], "diarization_enabled": True, "speaker_count": 3}
    output = done.outputs[0]
    assert output.duration_seconds == 3.64 and output.segments[0].speaker == "speaker_0"
    assert [w.text for w in output.words] == ["Send", "the", "report."]
    assert submit.call_count == 1


async def test_dashscope_puts_inline_recordings_in_temporary_storage(respx_mock):
    base = "https://dashscope.aliyuncs.com/api/v1"
    policy = respx_mock.get(f"{base}/uploads").mock(return_value=httpx.Response(200, json={"data": {
        "upload_host": "https://upload.example.test", "upload_dir": "dashscope-instant/x/2026-12-17",
        "policy": "p", "signature": "s", "oss_access_key_id": "id", "x_oss_object_acl": "private",
        "x_oss_forbid_overwrite": "true"}}))
    upload = respx_mock.post("https://upload.example.test").mock(return_value=httpx.Response(200))
    submit = respx_mock.post(f"{base}/services/audio/asr/transcription").mock(return_value=httpx.Response(
        200, json={"output": {"task_id": "task-2", "task_status": "PENDING"}}))
    p = provider(DashScopeProvider)
    task = await p.create_transcription_task(stt("qwen-audio-3.1-asr-flash-filetrans"))
    assert (await p.get_transcription_task(task.task_id)).status == "running"
    assert policy.calls[0].request.url.params["model"] == "qwen-audio-3.1-asr-flash-filetrans"
    fields = form(upload.calls[0].request)
    assert fields["OSSAccessKeyId"] == ["id"] and fields["key"][0].startswith("dashscope-instant/x/2026-12-17/")
    request = submit.calls[0].request
    assert request.headers["x-dashscope-ossresourceresolve"] == "enable"
    assert json.loads(request.content)["input"]["file_urls"][0] == "oss://" + fields["key"][0]


def test_dashscope_sends_short_recordings_one_way_and_long_ones_the_other():
    p = provider(DashScopeProvider)
    long = stt("qwen-audio-3.1-asr-flash")
    long.audio_seconds = 600
    assert "5 minutes" in p.transcription_request_error(long, "qwen-audio-3.1-asr-flash")
    assert p.transcription_request_error(long, "qwen-audio-3.1-asr-flash-filetrans") is None
    assert "returns text only" in p.transcription_request_error(stt("qwen3-asr-flash", timestamps="segment"),
                                                                "qwen3-asr-flash")


# --------------------------------------------------------------------------- #
# Volcengine: Doubao Speech and Ark
# --------------------------------------------------------------------------- #

async def test_doubao_speech_standard_edition_is_submitted_then_queried(respx_mock):
    base = "https://openspeech.bytedance.com/api/v3/auc/bigmodel"
    submit = respx_mock.post(f"{base}/submit").mock(return_value=httpx.Response(
        200, headers={"X-Api-Status-Code": "20000000", "X-Api-Message": "OK"}, content=b""))
    query = respx_mock.post(f"{base}/query").mock(side_effect=[
        httpx.Response(200, headers={"X-Api-Status-Code": "20000001"}, json={}),
        httpx.Response(200, headers={"X-Api-Status-Code": "20000000"}, json={
            "audio_info": {"duration": 2500},
            "result": {"text": "你好。再见。", "utterances": [
                {"text": "你好。", "start_time": 0, "end_time": 900, "additions": {"speaker": "1"},
                 "words": [{"text": "你", "start_time": 0, "end_time": 400}, {"text": "好", "start_time": 400,
                                                                                 "end_time": 900}]},
                {"text": "再见。", "start_time": 1200, "end_time": 2400, "additions": {"speaker": "2"}, "words": []}]}}),
    ])
    p = VolcengineProvider(BackendConfig(name="volcengine", type="volcengine", api_key="ark-secret",
                                         extra={"speech_api_key": "speech-secret"}))
    assert "volc.seedasr.auc" in p.transcription_models
    task = await p.create_transcription_task(stt("volc.seedasr.auc", uri=REMOTE, diarization=True,
                                                 keyterms=["豆包"], timestamps="word"))
    assert (await p.get_transcription_task(task.task_id)).status == "running"
    assert (await p.get_transcription_task(task.task_id)).status == "running"
    done = await p.get_transcription_task(task.task_id)
    assert done.status == "succeeded", done.error
    sent = submit.calls[0].request
    assert sent.headers["x-api-key"] == "speech-secret" and "authorization" not in sent.headers
    assert sent.headers["x-api-resource-id"] == "volc.seedasr.auc" and sent.headers["x-api-sequence"] == "-1"
    assert query.calls[0].request.headers["x-api-request-id"] == sent.headers["x-api-request-id"]
    body = json.loads(sent.content)
    assert body["audio"] == {"format": "mp3", "url": REMOTE}
    assert body["request"]["enable_speaker_info"] is True and body["request"]["show_utterances"] is True
    assert json.loads(body["request"]["corpus"]["context"]) == {"hotwords": [{"word": "豆包"}]}
    output = done.outputs[0]
    assert output.text == "你好。再见。" and output.duration_seconds == 2.5
    assert [(s.text, s.speaker) for s in output.segments] == [("你好。", "speaker_0"), ("再见。", "speaker_1")]


async def test_doubao_flash_takes_base64_and_the_older_console_keys(respx_mock):
    route = respx_mock.post("https://voice.example.test/api/v3/auc/bigmodel/recognize/flash").mock(
        return_value=httpx.Response(200, headers={"X-Api-Status-Code": "20000000"},
                                    json={"audio_info": {"duration": 2000}, "result": {"text": "Hello."}}))
    p = VolcengineProvider(BackendConfig(name="volcengine-transcription", type="volcengine", api_key="access",
                                         base_url="https://voice.example.test",
                                         extra={"transcription_only": True, "speech_app_key": "app"}))
    assert p.transcription_models == ["volc.seedasr.auc", "volc.bigasr.auc", "volc.bigasr.auc_turbo"]
    result = await run(p, stt("volc.bigasr.auc_turbo", language="en"))
    request = route.calls[0].request
    assert request.headers["x-api-app-key"] == "app" and request.headers["x-api-access-key"] == "access"
    body = json.loads(request.content)
    assert body["audio"]["data"] == base64.b64encode(WAV).decode() and body["audio"]["language"] == "en-US"
    assert result.outputs[0].text == "Hello."


def test_doubao_speech_needs_its_key_and_a_url_for_queued_recordings():
    ark_only = VolcengineProvider(BackendConfig(name="volcengine", type="volcengine", api_key="ark"))
    assert "volc.seedasr.auc" not in ark_only.transcription_models
    assert "own API key" in ark_only.transcription_request_error(stt("volc.seedasr.auc", uri=REMOTE),
                                                                 "volc.seedasr.auc")
    p = VolcengineProvider(BackendConfig(name="volcengine", type="volcengine", api_key="ark",
                                         extra={"speech_api_key": "s"}))
    assert "URL" in p.transcription_request_error(stt("volc.seedasr.auc"), "volc.seedasr.auc")
    assert "Chinese and English" in p.transcription_request_error(
        stt("volc.seedasr.auc", uri=REMOTE, language="fr", diarization=True), "volc.seedasr.auc")


async def test_ark_seed_model_is_asked_for_a_json_transcript(respx_mock):
    answer = {"language": "zh", "segments": [{"start_seconds": 0.0, "end_seconds": 1.2, "text": "挖到本命面霜了"}]}
    route = respx_mock.post("https://ark.cn-beijing.volces.com/api/v3/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}],
                                               "usage": {"prompt_tokens": 30, "completion_tokens": 20,
                                                         "total_tokens": 50}}))
    p = VolcengineProvider(BackendConfig(name="volcengine", type="volcengine", api_key="ark-secret"))
    result = await run(p, stt("doubao-seed-2-0-lite-260428", timestamps="segment"))
    request = route.calls[0].request
    assert request.headers["authorization"] == "Bearer ark-secret"
    content = json.loads(request.content)["messages"][0]["content"]
    assert content[0] == {"type": "input_audio",
                          "input_audio": {"data": base64.b64encode(WAV).decode(), "format": "wav"}}
    assert "start_seconds" in content[1]["text"]
    output = result.outputs[0]
    assert output.text == "挖到本命面霜了" and output.language == "zh" and output.segments[0].end_seconds == 1.2
    assert result.usage.output_tokens == 20


# --------------------------------------------------------------------------- #
# Vertex AI (a Gemini model asked to transcribe)
# --------------------------------------------------------------------------- #

async def test_vertex_asks_a_gemini_model_with_a_schema_and_audio_timestamps():
    calls = []

    async def generate_content(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            text=json.dumps({"language": "en", "segments": [
                {"start_seconds": 0, "end_seconds": 1.5, "speaker": "speaker_1", "text": "Morning."},
                {"start_seconds": 1.6, "end_seconds": 2.0, "speaker": "speaker_2", "text": "Hi."}]}),
            usage_metadata=SimpleNamespace(prompt_token_count=60, candidates_token_count=30, total_token_count=90))

    p = provider(VertexProvider)
    p._transcription_client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
        generate_content=generate_content)))
    result = await run(p, stt("gemini-3.5-flash-lite", timestamps="segment", diarization=True, max_speakers=2,
                              keyterms=["Contoso"]))
    assert result.status == "succeeded", result.error
    call = calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["config"].audio_timestamp is True and call["config"].response_mime_type == "application/json"
    instructions = call["contents"][0].parts[1].text
    assert "at most 2 speakers" in instructions and "Contoso" in instructions
    output = result.outputs[0]
    assert output.text == "Morning.\nHi." and [s.speaker for s in output.segments] == ["speaker_0", "speaker_1"]
    assert result.usage.output_tokens == 30 and result.usage.input_duration_seconds == 2.0
