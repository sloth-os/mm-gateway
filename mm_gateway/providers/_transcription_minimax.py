"""MiniMax speech-to-text: ``POST /v1/speech_to_text`` (multipart, synchronous), with the speech key (paid accounts).

``asr-1.0`` transcribes up to 500 seconds (50 MB) of WAV, AIFF, FLAC, M4A (ALAC), MP3, AAC, Opus or Ogg, in 20
languages or a mix of them (the optional ``language`` header). ``verbose_json`` labels speakers (``S1``, ``S2``, ...)
and times sentences, or each word (Chinese: each character) with ``timestamp_level: word``; plain ``json`` is the
text and the duration. Recordings are uploaded (no URL input); the response names no language.
"""

from __future__ import annotations

from typing import Any

from mm_gateway.providers._transcription import (
    Piece, TranscriptionFailure, TranscriptionTaskMixin, read_recording, transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

MAX_BYTES = 50 * 1024 * 1024
MAX_SECONDS = 500
LANGUAGES = ("zh", "yue", "en", "ja", "ko", "th", "vi", "id", "ms", "fil", "ar", "tr", "fr", "de", "es", "it", "pt",
             "pl", "ru", "uk")
_FORMATS = {"wav", "aiff", "flac", "m4a", "mp3", "aac", "opus", "ogg"}


def _language(language: str) -> str:
    """MiniMax's tag: Cantonese is ``yue``; Tagalog is Filipino."""
    base, _, region = language.lower().partition("-")
    if base == "zh" and region in ("hk", "yue"):
        return "yue"
    return {"tl": "fil"}.get(base, base)


class MiniMaxTranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = ["asr-1.0"]
    transcription_base = "https://api.minimax.io"

    def _transcription_base(self) -> str:
        # Every MiniMax path starts with /v1; a base configured as ".../v1" (an aggregator's, say) names it too.
        base = super()._transcription_base().rstrip("/")
        return base.removesuffix("/v1") or base

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        if p.prompt is not None or p.keyterms is not None:
            return "This model takes no prompt or key terms."
        if p.max_speakers is not None:
            return "This model takes no speaker count."
        if p.language and _language(p.language) not in LANGUAGES:
            return "This model does not recognize the requested language."
        if request.audio_mime and RECORDING_EXTENSIONS.get(request.audio_mime) not in _FORMATS:
            return "This model takes WAV, AIFF, FLAC, M4A, MP3, AAC, Opus or Ogg recordings."
        if request.audio_seconds is not None and request.audio_seconds > MAX_SECONDS:
            return "This model takes recordings of up to 500 seconds."
        if request.audio_bytes is not None and request.audio_bytes > MAX_BYTES:
            return "This model takes recordings of up to 50 MB."
        return None

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        recording = await read_recording(request, max_bytes=MAX_BYTES, limit_label="50 MB",
                                         proxy_url=self.backend.extra.get("outbound_proxy"))
        if RECORDING_EXTENSIONS.get(recording.mime) not in _FORMATS:
            raise TranscriptionFailure("This model takes WAV, AIFF, FLAC, M4A, MP3, AAC, Opus or Ogg recordings.")
        if recording.seconds is not None and recording.seconds > MAX_SECONDS:
            raise TranscriptionFailure("The recording exceeds this model's 500-second limit.")
        detailed = bool(p.timestamps or p.diarization)
        data: dict[str, Any] = {"model": request.model, "response_format": "verbose_json" if detailed else "json"}
        if p.timestamps == "word":
            data["timestamp_level"] = "word"
        headers = {"language": _language(p.language)} if p.language else None
        body = (await self._transcription_call(
            "POST", "/v1/speech_to_text", data=data, headers=headers,
            files={"file": (recording.filename, recording.blob, recording.mime)},
        )).json()
        units = [Piece(text=s.get("text") or "", start=s.get("start"), end=s.get("end"), speaker=s.get("speaker"))
                 for s in body.get("segments") or [] if isinstance(s, dict)]
        # Word-level units are the words; the gateway groups them into sentences.
        segments, words = ([], units) if p.timestamps == "word" else (units, [])
        duration = body.get("duration") or self._recording_seconds(request, recording)
        output = transcript(request, text=body.get("text"), duration=duration, segments=segments, words=words)
        return output, TranscriptionUsage(input_duration_seconds=duration)
