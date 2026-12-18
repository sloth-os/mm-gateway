"""OpenRouter speech-to-text: ``POST /api/v1/audio/transcriptions`` (JSON, synchronous) with the OpenRouter key.

OpenRouter routes a transcription to the model named ``author/slug`` (``openai/gpt-transcribe``, ``x-ai/grok-stt-2.0``,
``elevenlabs/scribe-v2``, ...; its catalogue is dynamic, so any such id is accepted when pinned). The recording goes as
base64 (at most 25 MB; larger only for OpenAI and Groq models); ``verbose_json`` adds the language, the duration,
timed segments and words, and speaker labels when ``diarize`` is set. An option a model does not take is refused by
OpenRouter (400); ``prompt`` is honored only by some providers. Every response reports what it cost (``usage.cost``,
USD), which settles the task. Upstream providers time out after 60 s, so long recordings may fail.
"""

from __future__ import annotations

import base64
from typing import Any

from mm_gateway.providers._transcription import (
    Piece, TranscriptionTaskMixin, read_recording, transcript,
)
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

MAX_BYTES = 25 * 1024 * 1024


class OpenRouterTranscriptionMixin(TranscriptionTaskMixin):
    # OpenRouter's catalogue is dynamic: any author/slug id is accepted when pinned.
    transcription_models: list[str] = []
    transcription_base = "https://openrouter.ai/api/v1"
    transcription_timeout = 300.0

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        if request.parameters.max_speakers is not None:
            return "This model takes no speaker count."
        if request.audio_bytes is not None and request.audio_bytes > MAX_BYTES:
            return "This model takes recordings of up to 25 MB."
        return None

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        recording = await read_recording(request, max_bytes=MAX_BYTES, limit_label="25 MB",
                                         proxy_url=self.backend.extra.get("outbound_proxy"))
        body: dict[str, Any] = {
            "model": request.model,
            "input_audio": {"data": base64.b64encode(recording.blob).decode(), "format": recording.extension},
            "response_format": "verbose_json" if (p.timestamps or p.diarization) else "json",
        }
        if p.language:
            body["language"] = p.language.split("-", 1)[0].lower()
        if p.prompt is not None:
            body["prompt"] = p.prompt
        if p.timestamps:
            body["timestamp_granularities"] = ["segment", "word"] if p.timestamps == "word" else ["segment"]
        if p.diarization:
            body["diarize"] = True
        if p.keyterms:
            body["keyterms"] = list(p.keyterms)
        result = (await self._transcription_call("POST", "audio/transcriptions", json=body)).json()
        segments = [Piece(text=s.get("text") or "", start=s.get("start"), end=s.get("end"),
                          speaker=s.get("speaker_label") or s.get("speaker"))
                    for s in result.get("segments") or [] if isinstance(s, dict)]
        words = [Piece(text=w.get("word") or w.get("text") or "", start=w.get("start"), end=w.get("end"),
                       speaker=w.get("speaker_label") or w.get("speaker"), confidence=w.get("confidence"))
                 for w in result.get("words") or [] if isinstance(w, dict) and w.get("type") != "audio_event"]
        usage_body = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        duration = result.get("duration") or usage_body.get("seconds") or self._recording_seconds(request, recording)
        cost = usage_body.get("cost")
        usage = TranscriptionUsage(cost=float(cost) if isinstance(cost, (int, float)) else None,
                                   input_duration_seconds=usage_body.get("seconds") or duration,
                                   input_tokens=usage_body.get("input_tokens"),
                                   output_tokens=usage_body.get("output_tokens"),
                                   total_tokens=usage_body.get("total_tokens"))
        output = transcript(request, text=result.get("text"), language=result.get("language"), duration=duration,
                            segments=segments, words=words)
        return output, usage
