"""Fish Audio speech, voice cloning and voice design through the official Python SDK (``fish-audio-sdk``).

Speech: ``AsyncFishAudio.tts.convert`` sends ``POST /v1/tts`` (MessagePack, the model in the ``model`` header) and
returns the whole audio: MP3 at 32 or 44.1 kHz (64, 128 or 192 kbps), WAV or raw PCM (16-bit mono; 8, 16, 24, 32 or
44.1 kHz) or Opus at 48 kHz (24, 32, 48 or 64 kbps, automatic by default). A voice is a voice model id
(``reference_id``); without one the model speaks with its default voice. ``language`` (a BCP-47 tag) only chooses how
numbers, dates and symbols are spelled out; directions such as ``[whispers]`` are written in the text itself.

Cloning: ``voices.create`` (``POST /model``) makes a private voice model from 1-20 recordings (WAV, MP3, M4A or Opus)
and, optionally, their transcripts. A model trains after it is accepted (``state``: created, training, trained or
failed); with fast training most are ready at once, and the background monitor observes the rest with ``voices.get``.

Design: ``voice-design-1`` (``POST /v1/voice-design``, through the SDK's ``request``, as the SDK has no method for it
yet) returns candidate voices as WAV. The gateway asks for one and saves it as a private voice model with the call a
clone makes; the candidate is the voice's preview. A voice model speaks with every Fish Audio speech model.
"""

from __future__ import annotations

import base64
import struct
from typing import Any, Literal

import httpx
from fishaudio import AsyncFishAudio, TTSConfig

from mm_gateway.core.exceptions import ProviderNotConfiguredError
from mm_gateway.observability.httplog import backend_event_hooks
from mm_gateway.providers._http import proxy_kwargs
from mm_gateway.providers._speech import CreatedVoice, SpeechDesignMixin, SpeechTaskMixin, inline_audio, preview_audio
from mm_gateway.providers._speech_media import load_voice_sample
from mm_gateway.providers._transcription_fish import FishTranscriptionMixin
from mm_gateway.schemas.audio import AudioUsage, UnifiedAudioRequest, UnifiedVoiceDesignRequest, UnifiedVoiceRequest

_API = "https://api.fish.audio"
# Output encodings of POST /v1/tts: sample rates by format (the first is the API's default) and bitrates in kbps.
_SAMPLE_RATES = {"mp3": (44100, 32000), "wav": (44100, 8000, 16000, 24000, 32000),
                 "pcm": (44100, 8000, 16000, 24000, 32000), "opus": (48000,)}
_BITRATES = {"mp3": (64, 128, 192), "opus": (24, 32, 48, 64)}
# Recordings a voice model is made from (POST /model): WAV, MP3, M4A or Opus.
_SAMPLE_TYPES = {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/mp4", "audio/x-m4a", "audio/ogg"}
_MAX_SAMPLES = 20
# voice-design-1: a 1-2,000 character instruction and preview text of up to 150 characters (the API reference's
# schema; its guide says 300, and the stricter limit is kept).
_DESIGN_MODEL = "voice-design-1"
_MAX_DESCRIPTION = 2000
_MAX_PREVIEW = 150
_MAX_LANGUAGE = 35
_LATENCIES = ("normal", "balanced", "low")


def _wav(blob: bytes) -> tuple[bytes, int | None, int | None, float | None]:
    """A WAV whose sizes fit the bytes received, with its rate, channels and seconds (``None`` where unknown).

    A streamed WAV can declare placeholder sizes (0 or 0xFFFFFFFF) for audio not yet generated; those are set from
    the bytes received.
    """
    if len(blob) < 12 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        return blob, None, None, None
    rate = channels = bits = None
    offset = 12
    while offset + 8 <= len(blob):
        chunk, size = blob[offset:offset + 4], struct.unpack_from("<I", blob, offset + 4)[0]
        body = offset + 8
        if chunk == b"fmt " and body + 16 <= len(blob):
            channels, rate = struct.unpack_from("<HI", blob, body + 2)
            bits = struct.unpack_from("<H", blob, body + 14)[0]
        elif chunk == b"data":
            available = len(blob) - body
            if size in (0, 0xFFFFFFFF) or size > available:
                fixed = bytearray(blob)
                struct.pack_into("<I", fixed, 4, len(blob) - 8)
                struct.pack_into("<I", fixed, offset + 4, available)
                blob, size = bytes(fixed), available
            seconds = size / (rate * channels * bits // 8) if rate and channels and bits else None
            return blob, rate, channels, seconds
        offset = body + size + (size & 1)
    return blob, rate, channels, None


class FishAudioProvider(SpeechDesignMixin, SpeechTaskMixin, FishTranscriptionMixin):
    name = "fish"
    # s3-pro-free (S3 Pro at $0 under fair-use limits, for testing and prototyping) is served only when configured
    # (extra.audio_model or models.audio), so cost-optimized routing never moves production speech to it on its own.
    audio_models = ["s3-pro", "drama-3", "s2.1-pro", "s2-pro", "s1"]
    voice_design_models = [_DESIGN_MODEL]
    # No voice model: the speech model's own default voice.
    default_voice = ""
    default_speech_base = _API

    def __init__(self, backend):
        super().__init__(backend)
        if not backend.api_key:
            raise ProviderNotConfiguredError(self.name)
        latency = backend.extra.get("latency")
        if latency is not None and latency not in _LATENCIES:
            raise ValueError("Fish Audio latency must be normal, balanced or low.")
        self._latency = latency
        self._client = self._sdk(backend.api_key, self._speech_base())
        design_key = backend.extra.get("voice_design_api_key")
        separate = design_key or backend.extra.get("voice_design_base_url")
        self._design_client = (self._sdk(design_key or backend.api_key, self._speech_base(design=True))
                               if separate else self._client)

    def _sdk(self, api_key: str, base_url: str) -> AsyncFishAudio:
        # The gateway's own HTTP client carries the outbound proxy and request logging. A client handed to the SDK
        # keeps its own timeout (5 s when none is set), so it gets the speech adapters' 240 s.
        http = httpx.AsyncClient(timeout=240.0, event_hooks=backend_event_hooks(),
                                 **proxy_kwargs(self.backend.extra.get("outbound_proxy")))
        return AsyncFishAudio(api_key=api_key, base_url=base_url.rstrip("/"), httpx_client=http)

    def audio_request_error(self, request, model):
        if isinstance(request, UnifiedVoiceDesignRequest):
            if len(request.description) > _MAX_DESCRIPTION:
                return "This voice design model takes a description of up to 2,000 characters."
            preview = request.parameters.preview_text
            if preview is not None and len(preview) > _MAX_PREVIEW:
                return "This voice design model reads preview text of up to 150 characters, or writes its own."
            return None
        if isinstance(request, UnifiedVoiceRequest):
            p = request.parameters
            samples = request.sample_parts()
            if request.consent.recording_uri or request.prompt_part():
                return "This cloning model takes recordings of the speaker without a consent recording or prompt clip."
            if len(samples) > _MAX_SAMPLES:
                return "This cloning model takes up to 20 recordings."
            if any(part.transcript for part in samples) and not all(part.transcript for part in samples):
                return "This cloning model takes a transcript for every recording or for none."
            if p.language is not None or p.preview_text is not None:
                return "This cloning model does not take a language or preview text."
            if None not in (p.remove_background_noise, p.normalize_volume) \
                    and p.remove_background_noise != p.normalize_volume:
                return "This cloning model removes background noise and levels volume together, or does neither."
            return None
        p = request.parameters
        if not request.native_voice_id and p.voice not in self.voice_presets():
            return "Voice preset is unavailable for this model."
        if p.instructions is not None or p.seed is not None:
            return "This model takes delivery directions in [brackets] in the text, not instructions or a seed."
        if p.delivery == "remote":
            return "This model returns inline audio only."
        if p.timestamps is not None:
            return "This model does not time its words."
        fmt = p.file_format or "mp3"
        if fmt not in _SAMPLE_RATES:
            return "This model returns MP3, WAV, PCM or Opus audio."
        if p.sample_rate_hz is not None and p.sample_rate_hz not in _SAMPLE_RATES[fmt]:
            return "This model does not support the requested sample rate for this format."
        if p.bitrate_kbps is not None and p.bitrate_kbps not in _BITRATES.get(fmt, ()):
            return "This model sets a bitrate for MP3 (64, 128 or 192 kbps) and Opus (24, 32, 48 or 64 kbps) only."
        if p.speed is not None and not 0.5 <= p.speed <= 2:
            return "This model supports speed from 0.5 to 2."
        if p.language is not None and len(p.language) > _MAX_LANGUAGE:
            return "This model takes a language tag of up to 35 characters."
        return None

    async def _synthesize(self, request: UnifiedAudioRequest):
        p = request.parameters
        fmt = p.file_format or "mp3"
        config: dict[str, Any] = {"format": fmt}
        if p.sample_rate_hz is not None:
            config["sample_rate"] = p.sample_rate_hz
        if p.bitrate_kbps is not None:
            config["mp3_bitrate" if fmt == "mp3" else "opus_bitrate"] = p.bitrate_kbps
        if self._latency is not None:
            config["latency"] = self._latency
        audio = await self._client.tts.convert(
            text=request.text, reference_id=self._voice_id(request) or None, speed=p.speed, language=p.language,
            config=TTSConfig(**config), model=request.model,
        )
        rate, channels, seconds = p.sample_rate_hz or _SAMPLE_RATES[fmt][0], 1, None
        if fmt == "wav":
            audio, wav_rate, wav_channels, seconds = _wav(audio)
            rate, channels = wav_rate or rate, wav_channels or channels
        elif fmt == "pcm":
            seconds = len(audio) / 2 / rate
        duration = round(seconds, 3) if seconds is not None else None
        output = inline_audio(audio, fmt, sample_rate_hz=rate, channels=channels, duration_seconds=duration)
        return [output], AudioUsage(input_characters=len(request.text), duration_seconds=duration)

    @staticmethod
    def _created(voice: Any, preview=None) -> CreatedVoice:
        if voice.state == "failed":
            raise ValueError("Fish Audio could not train the voice model")
        return CreatedVoice(voice.id, preview=preview, ready=voice.state == "trained")

    async def _clone(self, request: UnifiedVoiceRequest) -> CreatedVoice:
        p = request.parameters
        samples = request.sample_parts()
        recordings = []
        for part in samples:
            _, blob, mime = await load_voice_sample(part.uri, proxy_url=self.backend.extra.get("outbound_proxy"))
            if mime not in _SAMPLE_TYPES:
                raise ValueError("Fish Audio voice models take WAV, MP3, M4A or Opus recordings")
            recordings.append(blob)
        options: dict[str, Any] = {}
        if p.description is not None:
            options["description"] = p.description
        if all(part.transcript for part in samples):
            options["texts"] = [part.transcript for part in samples]
        # enhance_audio_quality removes background noise and levels the recordings before training (on by default).
        enhance = p.remove_background_noise if p.remove_background_noise is not None else p.normalize_volume
        if enhance is not None:
            options["enhance_audio_quality"] = enhance
        voice = await self._client.voices.create(title=p.name, voices=recordings, visibility="private", **options)
        return self._created(voice)

    async def _voice_state(self, native_voice_id: str) -> Literal["ready", "preparing", "failed"]:
        # Reading one voice model takes tts:write (or models:read), which any key that speaks has.
        state = (await self._client.voices.get(native_voice_id)).state
        return "ready" if state == "trained" else "failed" if state == "failed" else "preparing"

    async def _design(self, request: UnifiedVoiceDesignRequest) -> CreatedVoice:
        p = request.parameters
        body: dict[str, Any] = {"instruction": request.description, "n": 1}
        if p.preview_text:
            body["reference_text"] = p.preview_text
        if p.language:
            body["language"] = p.language
        model = self.backend.extra.get("voice_design_model") or _DESIGN_MODEL
        # Billed once a successful request, whatever the number of candidates; the gateway saves one.
        response = await self._design_client.request("POST", "/v1/voice-design", body=body,
                                                     request_options={"additional_headers": {"model": model}})
        candidates = [candidate for candidate in response.json().get("candidates") or []
                      if isinstance(candidate, dict) and candidate.get("audio_base64")]
        if not candidates:
            raise ValueError("Fish Audio designed no voice")
        chosen = min(candidates, key=lambda candidate: candidate.get("index") or 0)
        audio = base64.b64decode(chosen["audio_base64"], validate=True)
        # The preview is checked before the voice is saved, so a malformed candidate leaves no voice model behind.
        duration_ms = chosen.get("duration_ms")
        preview = preview_audio(audio, "audio/wav", sample_rate_hz=chosen.get("sample_rate"),
                                duration_seconds=duration_ms / 1000 if isinstance(duration_ms, (int, float)) else None)
        options: dict[str, Any] = {}
        if text := chosen.get("text") or p.preview_text:
            options["texts"] = [text]
        # POST /model takes the candidates' signatures (voice_design_signatures) to mark a voice model as designed.
        # The API reference's candidate schema does not list one yet, so it is sent only when a candidate has it.
        if signature := chosen.get("signature"):
            options["request_options"] = {"additional_body_params": {"voice_design_signatures": [signature]}}
        # A designed voice is clean studio audio: nothing to enhance.
        voice = await self._design_client.voices.create(title=p.name, voices=[audio], visibility="private",
                                                        enhance_audio_quality=False, **options)
        return self._created(voice, preview)
