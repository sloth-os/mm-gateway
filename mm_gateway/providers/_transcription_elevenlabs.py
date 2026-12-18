"""ElevenLabs Speech to Text: ``POST /v1/speech-to-text`` (multipart, synchronous), with the speech key.

Scribe v3 (2026-11-09, recommended), Scribe v2 and Scribe v2 Medical take a recording (uploaded, or fetched by
ElevenLabs from ``source_url``) of up to 5 GB and 15 hours, an ISO 639-1/-3 language (detected otherwise), speaker
labels (``diarize``, with at most ``num_speakers`` speakers, 1-32) and up to 1,000 key terms (50 characters and five
words each; billed as an add-on). The response times every word (``timestamps_granularity: word``), with its speaker
and log-probability; the gateway groups words into sentences for segments. Audio-event tags such as ``(laughter)``
are turned off so the transcript is speech only. Scribe v1 is retired: ElevenLabs now serves its names with Scribe v3.
"""

from __future__ import annotations

import math
from typing import Any

from mm_gateway.providers._transcription import (
    Piece, TranscriptionTaskMixin, read_recording, transcript,
)
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

# The gateway's own ceiling for an upload it sends on (ElevenLabs takes up to 5 GB, or a URL).
MAX_BYTES = 300 * 1024 * 1024
MAX_KEYTERMS = 1000
MAX_KEYTERM_CHARS = 50
MAX_KEYTERM_WORDS = 5
_KEYTERM_FORBIDDEN = set("<>{}[]\\")


class ElevenLabsTranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = ["scribe_v3", "scribe_v2", "scribe_v2_medical"]
    transcription_base = "https://api.elevenlabs.io"

    def _transcription_headers(self) -> dict[str, str]:
        return {"xi-api-key": self.backend.api_key}

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        if p.prompt is not None:
            return "This model takes key terms, not a prompt."
        if p.keyterms:
            if len(p.keyterms) > MAX_KEYTERMS:
                return "This model takes up to 1,000 key terms."
            if any(len(term) > MAX_KEYTERM_CHARS or len(term.split()) > MAX_KEYTERM_WORDS
                   or set(term) & _KEYTERM_FORBIDDEN for term in p.keyterms):
                return "This model takes key terms of up to 50 characters and five words, without <>{}[] or \\."
        return None

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        data: dict[str, Any] = {
            "model_id": request.model,
            "tag_audio_events": "false",
            "timestamps_granularity": "word" if (p.timestamps or p.diarization) else "none",
        }
        if p.language:
            data["language_code"] = p.language.split("-", 1)[0].lower()
        if p.diarization:
            data["diarize"] = "true"
            if p.max_speakers is not None:
                data["num_speakers"] = str(p.max_speakers)
        if p.keyterms:
            data["keyterms"] = list(p.keyterms)
        recording = None
        if request.inline:
            recording = await read_recording(request, max_bytes=MAX_BYTES, limit_label="300 MB upload",
                                             proxy_url=self.backend.extra.get("outbound_proxy"))
            files: dict[str, Any] = {"file": (recording.filename, recording.blob, recording.mime)}
        else:
            # ElevenLabs fetches the recording itself (a part without a file name keeps the form multipart).
            files = {"source_url": (None, request.audio_uri)}
        body = (await self._transcription_call("POST", "/v1/speech-to-text", data=data, files=files)).json()
        words = []
        for word in body.get("words") or []:
            if not isinstance(word, dict) or word.get("type", "word") != "word":
                continue
            logprob = word.get("logprob")
            confidence = math.exp(logprob) if isinstance(logprob, (int, float)) and logprob <= 0 else None
            words.append(Piece(text=word.get("text") or "", start=word.get("start"), end=word.get("end"),
                               speaker=word.get("speaker_id"), confidence=confidence))
        duration = body.get("audio_duration_secs") or self._recording_seconds(request, recording)
        output = transcript(request, text=body.get("text"), language=body.get("language_code"), duration=duration,
                            words=words)
        return output, TranscriptionUsage(input_duration_seconds=duration)
