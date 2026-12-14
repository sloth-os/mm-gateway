"""Live speech smoke selection and output validation without live credentials."""

import json

import httpx
import pytest

from tests.e2e import smoke


@pytest.fixture(autouse=True)
def clear_provider_environment(monkeypatch):
    names = {name for row in smoke.PROVIDERS for name in row[1:] if name}
    names.update(f"{provider.upper()}_{kind}_{suffix}" for provider in smoke.AUDIO_PROVIDERS
                 for kind in ("AUDIO", "TTS", "VOICE_DESIGN") for suffix in ("API_KEY", "BASE_URL", "MODEL"))
    names.update({"E2E_BACKEND", "E2E_AUDIO_MODEL", "E2E_IMAGE_MODEL", "E2E_VIDEO_MODEL", "E2E_MUSIC_MODEL",
                  "E2E_VOICE_DESIGN_SPEAK"})
    for name in names:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("provider", smoke.AUDIO_PROVIDERS)
def test_speech_requires_complete_configuration_and_supports_pinned_backend(monkeypatch, provider):
    prefix = provider.upper() + "_AUDIO_"
    monkeypatch.setenv(prefix + "API_KEY", "test-key")
    monkeypatch.setenv(prefix + "BASE_URL", "https://speech.example")
    assert smoke.candidates() == []
    monkeypatch.setenv(prefix + "MODEL", "speech-model")
    assert smoke.candidates() == [(provider, "audio", "speech-model")]
    monkeypatch.setenv("E2E_BACKEND", provider)
    monkeypatch.setenv("E2E_AUDIO_MODEL", "override-model")
    assert smoke.candidates() == [(provider, "audio", "override-model")]
    monkeypatch.setenv("E2E_BACKEND", "xai")
    with pytest.raises(ValueError, match="no image/video/music/audio"):
        smoke.candidates()


@pytest.mark.parametrize("uri", ["data:audio/mpeg;base64,YXVkaW8=", "data:audio/mpeg;base64,"])
def test_speech_smoke_polls_audio_and_validates_nonempty_bytes(uri):
    paths = []

    def handle(request):
        paths.append(request.url.path)
        if request.method == "POST":
            assert json.loads(request.content)["parameters"]["file_format"] == "mp3"
            return httpx.Response(202, headers={"location": "/v1/audio/aud_test"}, json={"id": "aud_test"})
        return httpx.Response(200, json={"status": "succeeded", "outputs": [{"mime_type": "audio/mpeg", "uri": uri}]})

    with httpx.Client(base_url="http://gateway", transport=httpx.MockTransport(handle)) as client:
        if uri.endswith(","):
            with pytest.raises(RuntimeError, match="empty audio"):
                smoke.generate_audio(client, "speech-model")
        else:
            assert smoke.generate_audio(client, "speech-model") == "audio/mpeg, 5 bytes"
    assert paths == ["/v1/audio", "/v1/audio/aud_test"]


def test_tts_names_are_a_speech_triple_and_voice_design_adds_its_own_candidate(monkeypatch):
    for kind, model in (("TTS", "minimax-speech-2.8-turbo"), ("VOICE_DESIGN", "minimax-voice-design")):
        monkeypatch.setenv(f"MINIMAX_{kind}_API_KEY", "test-key")
        monkeypatch.setenv(f"MINIMAX_{kind}_BASE_URL", "https://aggregator.example/v1")
        monkeypatch.setenv(f"MINIMAX_{kind}_MODEL", model)
    # The voice is designed for, and spoken by, the speech model; the design model is the upstream's own name.
    assert smoke.candidates() == [("minimax", "audio", "minimax-speech-2.8-turbo"),
                                  ("minimax", "voice_design", "minimax-speech-2.8-turbo")]
    monkeypatch.delenv("MINIMAX_VOICE_DESIGN_MODEL")
    assert smoke.candidates() == [("minimax", "audio", "minimax-speech-2.8-turbo")]


@pytest.mark.parametrize("speak", ["1", "0"])
def test_voice_design_smoke_checks_the_preview_then_speaks_with_the_voice(monkeypatch, speak):
    monkeypatch.setenv("E2E_VOICE_DESIGN_SPEAK", speak)
    calls = []

    def handle(request):
        calls.append((request.method, request.url.path))
        body = json.loads(request.content) if request.content else {}
        if request.url.path == "/v1/voices/designs":
            assert body["input"][0]["type"] == "text" and body["parameters"]["preview_text"]
            return httpx.Response(202, headers={"location": "/v1/voices/voice_d"}, json={"id": "voice_d"})
        if request.url.path == "/v1/voices/voice_d":
            return httpx.Response(200, json={"id": "voice_d", "kind": "designed", "status": "succeeded",
                                             "model": "speech-model", "preview": {
                                                 "uri": "data:audio/mpeg;base64,cHJldmlldw==",
                                                 "mime_type": "audio/mpeg"}})
        if request.method == "POST":
            assert body["parameters"]["voice"] == "voice_d" and body["model"] == "speech-model"
            return httpx.Response(202, headers={"location": "/v1/audio/aud_d"}, json={"id": "aud_d"})
        return httpx.Response(200, json={"status": "succeeded",
                                         "outputs": [{"mime_type": "audio/mpeg", "uri": "data:audio/mpeg;base64,YXVkaW8="}]})

    with httpx.Client(base_url="http://gateway", transport=httpx.MockTransport(handle)) as client:
        result = smoke.design_voice(client, "speech-model")
    assert result.startswith("designed voice_d, preview audio/mpeg 7 bytes")
    spoke = [("POST", "/v1/audio"), ("GET", "/v1/audio/aud_d")]
    assert calls == [("POST", "/v1/voices/designs"), ("GET", "/v1/voices/voice_d"), *(spoke if speak == "1" else [])]
