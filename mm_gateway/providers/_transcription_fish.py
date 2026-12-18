"""Fish Audio speech-to-text through the official SDK: ``asr.transcribe`` sends ``POST /v1/asr`` (MessagePack, the
model in a ``model`` header) and returns the whole transcript. Keys need the ``stt:write`` scope (classic keys have it).

``transcribe-2-pro`` (2026-12-02, recommended) and ``transcribe-1-pro`` take up to 60 minutes of WAV, MP3, AAC/M4A,
FLAC, Ogg, WebM/Matroska or MOV, label speakers (``diarize``, with an upper bound on their number) and time each word
(Chinese and Japanese: each character), without punctuation; their speaker turns, punctuated, are the transcript's
segments. ``transcribe-2-pro`` also takes up to 128 key terms. ``transcribe-1`` (short clips, up to 50 MiB) is
deprecated and retires on 2026-12-31, after which Fish Audio serves it with ``transcribe-2-pro``. Recordings are
uploaded (no URL input). Cue tags such as ``[laughter]`` are turned off; inline ``<|speaker:N|>`` markers are removed
from the text.
"""

from __future__ import annotations

import re
from typing import Any

from mm_gateway.providers._transcription import (
    MAX_RECORDING_BYTES, Piece, TranscriptionFailure, TranscriptionTaskMixin, read_recording, transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

_PRO = ("transcribe-2-pro", "transcribe-1-pro")
_LEGACY = "transcribe-1"
_PRO_FORMATS = {"wav", "mp3", "aac", "m4a", "mp4", "flac", "ogg", "opus", "webm", "mkv", "mov"}
_LEGACY_FORMATS = {"wav", "mp3", "aac", "flac", "ogg", "opus"}
_LEGACY_MAX_BYTES = 50 * 1024 * 1024
_MAX_PRO_SECONDS = 3600
MAX_KEYTERMS = 128
_KEYTERM_FORBIDDEN = set(",\\<>[]{}")
_KEYTERM_PREFIXES = ("style:", "format:", "verbatim:", "tags:", "language hint:", "glossary:")
_SPEAKER_MARKER = re.compile(r"\s*<\|speaker:\d+\|>\s*")


def _clean(text: str | None) -> str:
    """The transcript without Fish Audio's inline speaker markers."""
    return _SPEAKER_MARKER.sub(" ", text or "").strip()


class FishTranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = ["transcribe-2-pro", "transcribe-1-pro", _LEGACY]

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        pro = model in _PRO
        if p.prompt is not None:
            return "This model takes no prompt."
        if (p.diarization or p.max_speakers is not None) and not pro:
            return "This model does not label speakers."
        if p.timestamps == "word" and not pro:
            return "This model does not time words."
        if p.keyterms:
            if model != "transcribe-2-pro":
                return "This model takes no key terms."
            if len(p.keyterms) > MAX_KEYTERMS or any(
                    len(term) > 50 or len(term.split()) > 8 or set(term) & _KEYTERM_FORBIDDEN
                    or term.lower().startswith(_KEYTERM_PREFIXES) for term in p.keyterms):
                return "This model takes up to 128 key terms of up to 50 characters and eight words, without commas."
        formats = _PRO_FORMATS if pro else _LEGACY_FORMATS
        if request.audio_mime and RECORDING_EXTENSIONS.get(request.audio_mime) not in formats:
            return "This model does not take recordings in this format."
        if pro and request.audio_seconds is not None and request.audio_seconds > _MAX_PRO_SECONDS:
            return "This model takes recordings of up to 60 minutes."
        if not pro and request.audio_bytes is not None and request.audio_bytes > _LEGACY_MAX_BYTES:
            return "This model takes recordings of up to 50 MiB."
        return None

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        pro = request.model in _PRO
        recording = await read_recording(
            request, max_bytes=MAX_RECORDING_BYTES if pro else _LEGACY_MAX_BYTES,
            limit_label=None if pro else "50 MiB", proxy_url=self.backend.extra.get("outbound_proxy"))
        if RECORDING_EXTENSIONS.get(recording.mime) not in (_PRO_FORMATS if pro else _LEGACY_FORMATS):
            raise TranscriptionFailure("This model does not take recordings in this format.")
        options: dict[str, Any] = {"include_timestamps": bool(p.timestamps or p.diarization)}
        if p.language:
            options["language"] = p.language if pro else p.language.split("-", 1)[0].lower()
        if pro:
            options["tag_audio_events"] = False
            if p.diarization:
                options["diarize"] = True
                if p.max_speakers is not None:
                    options["max_speakers"] = p.max_speakers
            elif not p.timestamps:
                # A plain transcript: no speaker markers. With timestamps, the default ("auto") keeps the speaker
                # turns, which are the punctuated segments.
                options["diarize"] = False
            if p.keyterms:
                options["keyterms"] = list(p.keyterms)
        result = await self._client.asr.transcribe(audio=recording.blob, model=request.model,
                                                   request_options={"timeout": self.transcription_timeout},
                                                   **options)
        timed = [Piece(text=s.text, start=s.start, end=s.end) for s in result.segments or []]
        if pro:
            words = timed
            segments = [Piece(text=_clean(turn.text), start=turn.start, end=turn.end, speaker=turn.speaker)
                        for turn in result.speaker_turns or []]
        else:
            words, segments = [], timed
        duration = result.duration or self._recording_seconds(request, recording)
        output = transcript(request, text=_clean(result.text), language=result.language_code or result.language,
                            duration=duration, segments=segments, words=words)
        return output, TranscriptionUsage(input_duration_seconds=duration)
