"""Model Studio (DashScope) speech: Qwen-Audio-TTS and CosyVoice, with voice design.

Speech: ``POST {base}/services/audio/tts/SpeechSynthesizer`` (non-real-time, non-streaming) with every control in
``input``; the answer is a URL of the finished audio, valid for 24 hours, which remote delivery returns and inline
delivery downloads. Design: ``POST {base}/services/audio/tts/customization`` with ``model: voice-enrollment`` and
``action: create_voice``; the voice is bound to the ``target_model`` it was designed for, and only that model can
speak it. Each Model Studio account holds up to 1,000 cloned and designed voices together.
"""

from __future__ import annotations

import base64
from typing import Any
from urllib.parse import urlsplit

import httpx

from mm_gateway.providers._http import proxy_kwargs
from mm_gateway.providers._speech import MIME_TYPES, CreatedVoice, SpeechDesignMixin, inline_audio, preview_audio
from mm_gateway.schemas.api import AudioOutput
from mm_gateway.schemas.audio import AudioUsage, UnifiedAudioRequest, UnifiedVoiceDesignRequest

_API = "https://dashscope.aliyuncs.com/api/v1"
_DESIGN_MODEL = "voice-enrollment"
_QWEN_31 = ("qwen-audio-3.1-tts-plus", "qwen-audio-3.1-tts-flash")
_SAMPLE_RATES = {8000, 12000, 16000, 22050, 24000, 44100, 48000}
_OPUS_RATES = {8000, 12000, 16000, 24000, 48000}
# language_hints of Qwen-Audio-TTS / CosyVoice synthesis (one code a request; ISO "tl" is Filipino).
_LANGUAGES = {"zh", "en", "fr", "de", "ja", "ko", "ru", "pt", "th", "id", "vi", "es", "it", "ms", "fil", "ar"}
_DESIGN_LANGUAGES = {"zh", "en"}
_MAX_DOWNLOAD = 50 * 1024 * 1024


def _primary(language: str) -> str:
    code = language.split("-", 1)[0].lower()
    return "fil" if code == "tl" else code


class DashScopeSpeechMixin(SpeechDesignMixin):
    audio_models = [*_QWEN_31, "qwen-audio-3.0-tts-plus", "qwen-audio-3.0-tts-flash",
                    "cosyvoice-v3.5-plus", "cosyvoice-v3.5-flash", "cosyvoice-v3-plus", "cosyvoice-v3-flash"]
    voice_design_models = [_DESIGN_MODEL]
    # A Qwen-Audio-TTS 3.1 system voice; other models have their own system voices (CosyVoice 3.5 none at all).
    default_voice = "longanhuan_v3.1"
    default_speech_base = _API

    def _speech_base(self, *, design: bool = False) -> str:
        base = super()._speech_base(design=design).rstrip("/")
        # Endpoints are "{host}/api/v1" (a regional or workspace domain); a bare host names only the domain.
        return base if urlsplit(base).path not in ("", "/") else f"{base}/api/v1"

    def audio_request_error(self, request, model):
        if isinstance(request, UnifiedVoiceDesignRequest):
            p = request.parameters
            if len(request.description) > 500:
                return "This voice design model takes a description of up to 500 characters."
            if not p.preview_text or not 15 <= len(p.preview_text) <= 200:
                return "This voice design model requires preview text of 15 to 200 characters."
            if p.language and _primary(p.language) not in _DESIGN_LANGUAGES:
                return "This voice design model designs Chinese or English voices."
            return None
        if not isinstance(request, UnifiedAudioRequest):
            return "This model does not clone voices here."
        p = request.parameters
        if not request.native_voice_id:
            if p.voice not in self.voice_presets():
                return "Voice preset is unavailable for this model."
            if p.voice == "default" and model not in _QWEN_31:
                return "This model has no default system voice: use a designed voice or a configured preset."
        fmt = p.file_format or "mp3"
        if fmt not in {"mp3", "wav", "pcm", "opus"}:
            return "This model returns MP3, WAV, PCM or Opus audio."
        if p.sample_rate_hz is not None and p.sample_rate_hz not in (_OPUS_RATES if fmt == "opus" else _SAMPLE_RATES):
            return "This model does not support the requested sample rate."
        if p.bitrate_kbps is not None and (fmt != "opus" or not 6 <= p.bitrate_kbps <= 510):
            return "This model sets a bitrate (6-510 kbps) for Opus only."
        if p.speed is not None and not 0.5 <= p.speed <= 2:
            return "This model supports speed from 0.5 to 2."
        if p.seed is not None and p.seed > 65535:
            return "This model takes a seed from 0 to 65535."
        if p.language and _primary(p.language) not in _LANGUAGES:
            return "This model does not support the requested language code."
        if p.timestamps is not None:
            return "This model does not time its words."
        return None

    async def _synthesize(self, request: UnifiedAudioRequest):
        p = request.parameters
        fmt = p.file_format or "mp3"
        payload: dict[str, Any] = {"text": request.text, "voice": self._voice_id(request), "format": fmt}
        if p.sample_rate_hz is not None:
            payload["sample_rate"] = p.sample_rate_hz
        if p.bitrate_kbps is not None:
            payload["bit_rate"] = p.bitrate_kbps
        if p.speed is not None:
            payload["rate"] = p.speed
        if p.seed is not None:
            payload["seed"] = p.seed
        if p.language:
            payload["language_hints"] = [_primary(p.language)]
        if p.instructions:
            payload["instruction"] = p.instructions
        result = (await self._speech_request("services/audio/tts/SpeechSynthesizer",
                                             json={"model": request.model, "input": payload})).json()
        output = result.get("output") or {}
        url = (output.get("audio") or {}).get("url")
        if not url or not url.startswith(("http://", "https://")):
            raise ValueError("DashScope returned no audio URL")
        details = {"sample_rate_hz": p.sample_rate_hz}
        if p.delivery == "remote":
            audio = AudioOutput(uri=url, mime_type=MIME_TYPES[fmt], **details)
        else:
            audio = inline_audio(await self._download(url), fmt, **details)
        usage = result.get("usage") or {}
        return [audio], AudioUsage(input_characters=usage.get("characters", len(request.text)))

    async def _download(self, url: str) -> bytes:
        """The finished audio from Model Studio's signed URL (no credentials are sent to it)."""
        blob = bytearray()
        async with httpx.AsyncClient(timeout=120, **proxy_kwargs(self.backend.extra.get("outbound_proxy"))) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    blob.extend(chunk)
                    if len(blob) > _MAX_DOWNLOAD:
                        raise ValueError("DashScope audio exceeds 50 MiB")
        return bytes(blob)

    async def _design(self, request: UnifiedVoiceDesignRequest) -> CreatedVoice:
        p = request.parameters
        # The enrollment ID selects the design API. Its target must still be a speech model.
        target = request.model
        if target in self.active_voice_design_models:
            target = self.audio_models[0] if self.audio_models else _QWEN_31[0]
        payload: dict[str, Any] = {"action": "create_voice", "target_model": target,
                                   "voice_prompt": request.description, "preview_text": p.preview_text,
                                   # Voice ids read {target_model}-vd-{prefix}-{unique}: alphanumeric, up to 10.
                                   "prefix": "gateway"}
        if p.language:
            payload["language_hints"] = [_primary(p.language)]
        body = {"model": self._voice_design_model(request.model, _DESIGN_MODEL), "input": payload,
                "parameters": {"sample_rate": 24000, "response_format": "wav"}}
        result = (await self._speech_request("services/audio/tts/customization", design=True, json=body)).json()
        output = result.get("output") or {}
        sample = output.get("preview_audio") or {}
        preview = None
        if sample.get("data"):
            preview = preview_audio(base64.b64decode(sample["data"], validate=True),
                                    {"wav": "audio/wav", "mp3": "audio/mpeg"}.get(sample.get("response_format")),
                                    sample_rate_hz=sample.get("sample_rate"))
        # The voice is bound to the model it was designed for: only that model can speak it.
        return CreatedVoice(output.get("voice_id"), preview=preview,
                            voice_model=output.get("target_model") or target)
