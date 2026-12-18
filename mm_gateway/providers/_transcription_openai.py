"""OpenAI speech-to-text: ``POST /v1/audio/transcriptions`` (multipart, synchronous).

``gpt-transcribe`` (July 2026) is OpenAI's current file model: languages as a list, key terms (``keywords``) and a
prompt, JSON text only. ``whisper-1`` returns timed segments and words (``verbose_json``); ``gpt-4o-transcribe-diarize``
labels speakers (``diarized_json``, which needs a chunking strategy past 30 s); ``gpt-4o-transcribe`` and
``gpt-4o-mini-transcribe`` return text. Every model but ``gpt-transcribe`` shuts down on 2027-02-26. Recordings are
uploaded (no URL input), at most 25 MB, as FLAC, MP3, MP4, MPEG, M4A, Ogg, WAV or WebM: OpenAI reads the format from
the file name.
"""

from __future__ import annotations

from typing import Any

from mm_gateway.providers._transcription import (
    Piece, TranscriptionFailure, TranscriptionTaskMixin, iso_language, read_recording, transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

MAX_BYTES = 25 * 1024 * 1024
_FORMATS = {"flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm"}
# Containers OpenAI knows by another extension.
_EXTENSION_ALIASES = {"opus": "ogg", "mov": "mp4"}
_DIARIZE = "gpt-4o-transcribe-diarize"
_WHISPER = "whisper-1"
_CURRENT = "gpt-transcribe"


def _extension(mime: str | None) -> str | None:
    extension = RECORDING_EXTENSIONS.get(mime or "")
    return _EXTENSION_ALIASES.get(extension, extension) if extension else None


def _language(language: str, *, listed: bool) -> str:
    """OpenAI's code for a language: ISO 639-1 (``gpt-transcribe`` also takes zh-cn, zh-tw and zh-hk)."""
    base, _, region = language.partition("-")
    if listed and base.lower() == "zh" and region.lower() in ("cn", "tw", "hk"):
        return f"zh-{region.lower()}"
    return iso_language(base) or base


class OpenAITranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = [_CURRENT, "gpt-4o-transcribe", "gpt-4o-mini-transcribe",
                            "gpt-4o-mini-transcribe-2025-12-15", "gpt-4o-mini-transcribe-2025-03-20", _DIARIZE,
                            _WHISPER]
    transcription_base = "https://api.openai.com/v1"

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        if p.max_speakers is not None:
            return "This model takes no speaker count."
        if p.diarization and model != _DIARIZE:
            return "This model does not label speakers."
        if p.timestamps == "word" and model != _WHISPER:
            return "This model does not time words."
        if p.timestamps == "segment" and model not in (_WHISPER, _DIARIZE):
            return "This model does not time segments."
        if p.prompt is not None and model == _DIARIZE:
            return "This model takes no prompt."
        if p.keyterms is not None and model != _CURRENT:
            return "This model takes no key terms."
        extension = _extension(request.audio_mime)
        if request.audio_mime and extension not in _FORMATS:
            return "This model takes FLAC, MP3, MP4, MPEG, M4A, Ogg, WAV or WebM recordings."
        if request.audio_bytes is not None and request.audio_bytes > MAX_BYTES:
            return "This model takes recordings of up to 25 MB."
        return None

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        model = request.model
        recording = await read_recording(request, max_bytes=MAX_BYTES, limit_label="25 MB",
                                         proxy_url=self.backend.extra.get("outbound_proxy"))
        extension = _extension(recording.mime)
        if extension not in _FORMATS:
            raise TranscriptionFailure("This model takes FLAC, MP3, MP4, MPEG, M4A, Ogg, WAV or WebM recordings.")
        data: dict[str, Any] = {"model": model}
        if p.language:
            if model == _CURRENT:
                data["languages[]"] = [_language(p.language, listed=True)]
            else:
                data["language"] = _language(p.language, listed=False)
        if p.prompt is not None:
            data["prompt"] = p.prompt
        if p.keyterms:
            data["keywords[]"] = list(p.keyterms)
        if model == _WHISPER and p.timestamps:
            data["response_format"] = "verbose_json"
            data["timestamp_granularities[]"] = ["segment", "word"] if p.timestamps == "word" else ["segment"]
        elif model == _DIARIZE:
            # Speaker-labelled segments; longer recordings need a chunking strategy.
            data["response_format"] = "diarized_json" if (p.diarization or p.timestamps) else "json"
            data["chunking_strategy"] = "auto"
        else:
            data["response_format"] = "json"
        response = await self._transcription_call(
            "POST", "audio/transcriptions", data=data,
            files={"file": (f"recording.{extension}", recording.blob, recording.mime)},
        )
        body = response.json()
        segments = [Piece(text=s.get("text") or "", start=s.get("start"), end=s.get("end"), speaker=s.get("speaker"))
                    for s in body.get("segments") or [] if isinstance(s, dict)]
        words = [Piece(text=w.get("word") or "", start=w.get("start"), end=w.get("end"))
                 for w in body.get("words") or [] if isinstance(w, dict)]
        language = body.get("language")
        if language is None and body.get("languages"):
            language = (body["languages"][0] or {}).get("code")
        usage_body = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        seconds = usage_body.get("seconds") if usage_body.get("type") == "duration" else None
        duration = body.get("duration") or seconds or self._recording_seconds(request, recording)
        usage = TranscriptionUsage(input_duration_seconds=seconds or duration,
                                   input_tokens=usage_body.get("input_tokens"),
                                   output_tokens=usage_body.get("output_tokens"),
                                   total_tokens=usage_body.get("total_tokens"))
        output = transcript(request, text=body.get("text"), language=language, duration=duration,
                            segments=segments, words=words)
        return output, usage
