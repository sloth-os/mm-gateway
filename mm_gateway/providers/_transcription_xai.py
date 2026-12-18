"""xAI speech-to-text: ``POST /v1/stt`` (multipart, synchronous), with the API key of xAI's other APIs.

``grok-voice-transcribe-2.0`` (September 2026; 1.0 was retired on 2026-10-02 and its name now reaches 2.0) detects 38+
languages, times every word, labels speakers (``diarize``) and takes up to 100 key terms (``keyterm``, repeated, 50
characters each). A recording is uploaded (up to 500 MB) or fetched by xAI from its URL. The response carries the text,
the language, the duration and the words, with no segments: the gateway groups the words into sentences.
"""

from __future__ import annotations

from typing import Any

from mm_gateway.providers._transcription import (
    Piece, TranscriptionTaskMixin, read_recording, transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

MAX_BYTES = 500 * 1024 * 1024
MAX_KEYTERMS = 100
MAX_KEYTERM_CHARS = 50
_FORMATS = {"wav", "mp3", "ogg", "opus", "flac", "aac", "mp4", "m4a", "mkv", "webm", "avi", "mov"}


class XAITranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = ["grok-voice-transcribe-2.0"]
    transcription_base = "https://api.x.ai"

    def _transcription_base(self) -> str:
        # Every xAI path starts with /v1; a base configured as ".../v1" names it too.
        base = super()._transcription_base().rstrip("/")
        return base.removesuffix("/v1") or base

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        if p.prompt is not None:
            return "This model takes key terms, not a prompt."
        if p.max_speakers is not None:
            return "This model takes no speaker count."
        if p.keyterms and (len(p.keyterms) > MAX_KEYTERMS or any(len(t) > MAX_KEYTERM_CHARS for t in p.keyterms)):
            return "This model takes up to 100 key terms of up to 50 characters."
        if request.audio_mime and RECORDING_EXTENSIONS.get(request.audio_mime) not in _FORMATS:
            return "This model takes WAV, MP3, Ogg, Opus, FLAC, AAC, MP4, M4A, MKV, WebM, AVI or MOV recordings."
        return None

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        data: dict[str, Any] = {"model": request.model}
        if p.language:
            data["language"] = p.language.lower()
        if p.diarization:
            data["diarize"] = "true"
        if p.keyterms:
            data["keyterm"] = list(p.keyterms)
        recording = None
        if request.inline:
            recording = await read_recording(request, max_bytes=MAX_BYTES, limit_label="500 MB",
                                             proxy_url=self.backend.extra.get("outbound_proxy"))
            # The file is the last part of the form (httpx writes it after the fields), as xAI requires.
            files = {"file": (recording.filename, recording.blob, recording.mime)}
            response = await self._transcription_call("POST", "/v1/stt", data=data, files=files)
        else:
            # xAI fetches the recording itself. A part without a file name keeps the form multipart.
            response = await self._transcription_call("POST", "/v1/stt", data=data,
                                                      files={"url": (None, request.audio_uri)})
        body = response.json()
        words = [Piece(text=w.get("text") or "", start=w.get("start"), end=w.get("end"), speaker=w.get("speaker"))
                 for w in body.get("words") or [] if isinstance(w, dict)]
        duration = body.get("duration") or self._recording_seconds(request, recording)
        output = transcript(request, text=body.get("text"), language=body.get("language"), duration=duration,
                            words=words)
        return output, TranscriptionUsage(input_duration_seconds=duration)
