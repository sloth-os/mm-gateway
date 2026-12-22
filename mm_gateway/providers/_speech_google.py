"""Gemini 3.8 TTS over the Interactions API, and voice design over the Voices API (Gemini API, v1beta).

Speech: ``POST /v1beta/interactions`` with the verbatim transcript as a ``user_input`` text block (``instructions``
become its ``speech_metadata`` style), ``response_format`` naming the audio and ``generation_config.speech_config``
the voice: a prebuilt name or a designed ``voice_...`` id. Unary requests return a 24 kHz mono 16-bit WAV, or raw
PCM (``audio/l16``) on request, inline in ``steps[].content[]``.

Design: ``POST /v1beta/voices`` with ``store: true`` and a ``prompted`` voice; the stored voice id (``voice_...``)
works with every Gemini 3.8 TTS model, and the response carries a WAV ``sample_audio`` of it.
"""

from __future__ import annotations

import base64
import io
import wave
from typing import Any

from mm_gateway.providers._speech import CreatedVoice, SpeechDesignMixin, inline_audio, preview_audio
from mm_gateway.schemas.audio import AudioUsage, UnifiedAudioRequest, UnifiedVoiceDesignRequest

_SAMPLE_RATES = {8000, 16000, 24000}
_DEFAULT_RATE = 24000


def _audio_block(data: dict[str, Any]) -> dict[str, Any] | None:
    """The last audio block of an interaction (``steps[].content[]``), else a top-level ``output_audio``."""
    found = None
    for step in data.get("steps") or []:
        for block in (step or {}).get("content") or []:
            if isinstance(block, dict) and block.get("type") == "audio" and block.get("data"):
                found = block
    if found is None and isinstance(data.get("output_audio"), dict) and data["output_audio"].get("data"):
        found = data["output_audio"]
    return found


class GoogleSpeechMixin(SpeechDesignMixin):
    audio_models = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
    default_voice = "Kore"
    default_speech_base = "https://generativelanguage.googleapis.com"

    def _speech_headers(self, api_key: str) -> dict[str, str]:
        return {"x-goog-api-key": api_key}

    def _speech_base(self, *, design: bool = False) -> str:
        # Paths name their API version; a base configured as ".../v1beta" or ".../v1" names it too.
        base = super()._speech_base(design=design).rstrip("/")
        for suffix in ("/v1beta", "/v1"):
            if base.endswith(suffix):
                return base.removesuffix(suffix)
        return base

    def audio_request_error(self, request, model):
        if isinstance(request, UnifiedVoiceDesignRequest):
            if request.parameters.preview_text is not None:
                return "This voice design model writes its own preview and takes no preview text."
            return None
        if not isinstance(request, UnifiedAudioRequest):
            return "This model does not clone voices."
        p = request.parameters
        if not request.native_voice_id and p.voice not in self.voice_presets():
            return "Voice preset is unavailable for this model."
        if p.file_format not in {None, "wav", "pcm"}:
            return "This model returns WAV or raw PCM audio."
        if p.sample_rate_hz is not None and p.sample_rate_hz not in _SAMPLE_RATES:
            return "This model supports 8000, 16000 or 24000 Hz."
        if p.delivery == "remote" or p.bitrate_kbps is not None:
            return "This model returns inline audio without a bitrate setting."
        if p.speed is not None or p.seed is not None:
            return "This model takes pace from instructions, not a speed or seed setting."
        if p.timestamps is not None:
            return "This model does not time its words."
        return None

    async def _synthesize(self, request: UnifiedAudioRequest):
        p = request.parameters
        fmt = p.file_format or "wav"
        text: dict[str, Any] = {"type": "text", "text": request.text}
        if p.instructions:
            # Sustained delivery (emotion, pace, tone) belongs in the turn's style, not in the transcript.
            text["annotations"] = [{"type": "speech_metadata", "style": p.instructions}]
        response_format: dict[str, Any] = {"type": "audio", "mime_type": "audio/l16" if fmt == "pcm" else "audio/wav"}
        if p.sample_rate_hz is not None:
            response_format["sample_rate"] = p.sample_rate_hz
        speech: dict[str, Any] = {"voice": self._voice_id(request)}
        if p.language:
            speech["language"] = p.language
        body = {"model": request.model, "input": [{"type": "user_input", "content": [text]}],
                "response_format": response_format, "generation_config": {"speech_config": [speech]}}
        block = _audio_block((await self._speech_request("v1beta/interactions", json=body)).json())
        if block is None:
            raise ValueError("Gemini returned no audio")
        blob = base64.b64decode(block["data"], validate=True)
        rate = p.sample_rate_hz or _DEFAULT_RATE
        if fmt == "wav" and blob[:4] == b"RIFF":
            with wave.open(io.BytesIO(blob)) as audio:
                rate, channels, frames = audio.getframerate(), audio.getnchannels(), audio.getnframes()
            duration = frames / rate if rate else None
        else:
            channels, duration = 1, len(blob) / 2 / rate
        if fmt == "wav" and blob[:4] != b"RIFF":
            # A headerless answer to a WAV request is the documented 16-bit mono PCM; give it its container.
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(rate)
                writer.writeframes(blob)
            blob = buffer.getvalue()
        output = inline_audio(blob, fmt, sample_rate_hz=rate, channels=channels,
                              duration_seconds=round(duration, 3) if duration is not None else None)
        return [output], AudioUsage(input_characters=len(request.text), duration_seconds=output.duration_seconds)

    async def _design(self, request: UnifiedVoiceDesignRequest) -> CreatedVoice:
        voice: dict[str, Any] = {"type": "prompted", "display_name": request.parameters.name,
                                 "prompted": {"input": request.description}}
        if request.parameters.language:
            voice["language_code"] = request.parameters.language
        if design_model := self.backend.extra.get("voice_design_model"):
            voice["model"] = design_model
        created = (await self._speech_request("v1beta/voices", design=True,
                                              json={"store": True, "voice": voice})).json()
        sample = created.get("sample_audio") or {}
        preview = None
        if sample.get("data"):
            preview = preview_audio(base64.b64decode(sample["data"], validate=True), sample.get("mime_type"))
        return CreatedVoice(created.get("id"), preview=preview)
