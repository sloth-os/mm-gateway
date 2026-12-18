"""Gemini API speech-to-text: Gemini Transcribe through ``generateContent`` with ``audioTranscriptionConfig``.

``gemini-transcribe-1`` (2026-12-10, Google's recommended model) transcribes up to 8 hours in 93 languages (detected,
code-switching included), times each word (``wordTimestamp``), labels up to 8 speakers on recordings of up to 15
minutes (``diarization``) and biases recognition toward up to 1,000 terms (``customVocabulary``).
``gemini-3.5-transcribe``, which it replaces with the same request, takes up to an hour (30 minutes with timestamps
or speakers). The response has one part per speaker turn (or language): its text, speaker label (``spk:0``), language
and timed words (``"0.100s"``). A recording of up to 20 MB goes inline; a larger one is uploaded to the Files API
first (kept 48 hours; the gateway deletes it once transcribed).
"""

from __future__ import annotations

import asyncio
import base64
import re
from typing import Any

from mm_gateway.providers._transcription import (
    MAX_RECORDING_BYTES, Piece, TranscriptionFailure, TranscriptionTaskMixin, read_recording,
    segments_from_words, transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

_INLINE_BYTES = 20 * 1024 * 1024
_FORMATS = {"wav", "mp3", "aiff", "aac", "ogg", "opus", "flac", "mpeg", "m4a", "webm"}
# The media type Gemini knows each container by.
_MIME = {"wav": "audio/wav", "mp3": "audio/mp3", "aiff": "audio/aiff", "aac": "audio/aac", "ogg": "audio/ogg",
         "opus": "audio/ogg", "flac": "audio/flac", "mpeg": "audio/mpeg", "m4a": "audio/m4a", "webm": "audio/webm"}
MAX_KEYTERMS = 1000
MAX_SPEAKERS = 8
# Longest recording, and longest with speaker labels (gemini-3.5-transcribe: with timestamps too).
_LIMITS = {"gemini-transcribe-1": (8 * 3600, 15 * 60, None), "gemini-3.5-transcribe": (3600, 30 * 60, 30 * 60)}
# Mandarin and Cantonese have locale codes of their own.
_CHINESE = {"": "cmn-Hans-CN", "cn": "cmn-Hans-CN", "sg": "cmn-Hans-CN", "tw": "cmn-Hant-TW", "hk": "yue-Hant-HK"}
_OFFSET = re.compile(r"^\s*(-?\d+(?:\.\d+)?)s\s*$")


def _seconds(value: Any) -> float | None:
    """A protobuf duration (``"1.250s"``) in seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    match = _OFFSET.match(value) if isinstance(value, str) else None
    return float(match.group(1)) if match else None


def _language_code(language: str) -> str:
    base, _, region = language.partition("-")
    if base.lower() == "zh":
        return _CHINESE.get(region.lower(), "cmn-Hans-CN")
    if base.lower() == "yue":
        return "yue-Hant-HK"
    return language


class GoogleTranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = ["gemini-transcribe-1", "gemini-3.5-transcribe"]
    transcription_base = "https://generativelanguage.googleapis.com"

    def _transcription_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.backend.api_key}

    def _transcription_base(self) -> str:
        # Paths name their API version; a base configured as ".../v1beta" or ".../v1" names it too.
        base = super()._transcription_base().rstrip("/")
        for suffix in ("/v1beta", "/v1"):
            if base.endswith(suffix):
                return base.removesuffix(suffix)
        return base

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        if p.prompt is not None:
            return "This model takes key terms, not a prompt."
        if p.max_speakers is not None:
            return "This model takes no speaker count."
        if p.keyterms and len(p.keyterms) > MAX_KEYTERMS:
            return "This model takes up to 1,000 key terms."
        if request.audio_mime and RECORDING_EXTENSIONS.get(request.audio_mime) not in _FORMATS:
            return "This model takes WAV, MP3, AIFF, AAC, Ogg, Opus, FLAC, MPEG, M4A or WebM recordings."
        longest, with_speakers, with_timestamps = _LIMITS.get(model, (None, None, None))
        seconds = request.audio_seconds
        if seconds is not None:
            if longest is not None and seconds > longest:
                return "The recording is longer than this model takes."
            if p.diarization and with_speakers is not None and seconds > with_speakers:
                return f"This model labels speakers only in recordings of up to {with_speakers // 60} minutes."
            if p.timestamps and with_timestamps is not None and seconds > with_timestamps:
                return f"This model times recordings of up to {with_timestamps // 60} minutes."
        return None

    async def _upload(self, blob: bytes, mime: str) -> dict[str, Any]:
        """A recording uploaded to the Files API (resumable protocol), once it is ready to use."""
        start = await self._transcription_call(
            "POST", "/upload/v1beta/files", json={"file": {"display_name": "recording"}},
            headers={"X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                     "X-Goog-Upload-Header-Content-Length": str(len(blob)),
                     "X-Goog-Upload-Header-Content-Type": mime})
        upload_url = start.headers.get("x-goog-upload-url")
        if not upload_url:
            raise TranscriptionFailure("The recording could not be uploaded to the provider.")
        done = await self._transcription_call(
            "POST", upload_url, content=blob,
            headers={"X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"})
        file = (done.json() or {}).get("file") or {}
        name = file.get("name")
        for _ in range(60):
            if file.get("state") in (None, "ACTIVE") and file.get("uri"):
                return file
            if file.get("state") == "FAILED" or not name:
                break
            await asyncio.sleep(2)
            file = (await self._transcription_call("GET", f"/v1beta/{name}")).json()
        raise TranscriptionFailure("The provider could not process the uploaded recording.")

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        recording = await read_recording(request, max_bytes=MAX_RECORDING_BYTES,
                                         proxy_url=self.backend.extra.get("outbound_proxy"))
        extension = RECORDING_EXTENSIONS.get(recording.mime)
        if extension not in _FORMATS:
            raise TranscriptionFailure(
                "This model takes WAV, MP3, AIFF, AAC, Ogg, Opus, FLAC, MPEG, M4A or WebM recordings.")
        mime = _MIME[extension]
        uploaded = None
        if len(recording.blob) <= _INLINE_BYTES:
            part: dict[str, Any] = {"inlineData": {"mimeType": mime, "data": base64.b64encode(recording.blob).decode()}}
        else:
            uploaded = await self._upload(recording.blob, mime)
            part = {"fileData": {"fileUri": uploaded["uri"], "mimeType": uploaded.get("mimeType") or mime}}
        config: dict[str, Any] = {}
        if p.language:
            config["languageCodes"] = [_language_code(p.language)]
        if p.keyterms:
            config["customVocabulary"] = list(p.keyterms)
        if p.timestamps or p.diarization:
            # Segments are built from the timed words (a turn can be long); speakers label each turn's words.
            config["wordTimestamp"] = True
        if p.diarization:
            config["diarization"] = True
        body: dict[str, Any] = {"contents": [{"role": "user", "parts": [part]}]}
        if config:
            body["generationConfig"] = {"audioTranscriptionConfig": config}
        try:
            result = (await self._transcription_call(
                "POST", f"/v1beta/models/{request.model}:generateContent", json=body)).json()
        finally:
            if uploaded is not None and uploaded.get("name"):
                try:
                    await self._transcription_call("DELETE", f"/v1beta/{uploaded['name']}")
                except Exception:  # noqa: BLE001 - Google deletes it after 48 hours anyway
                    pass
        candidates = result.get("candidates") or []
        content = (candidates[0] or {}).get("content") or {} if candidates else {}
        parts = content.get("parts") or []
        turns, words, languages = [], [], []
        for item in parts:
            info = item.get("audioTranscription") if isinstance(item, dict) else None
            if not isinstance(info, dict):
                continue
            speaker = info.get("speakerLabel")
            if info.get("languageCode"):
                languages.append(info["languageCode"])
            turn_words = [Piece(text=w.get("word") or "", start=_seconds(w.get("startOffset")),
                                end=_seconds(w.get("endOffset")), speaker=speaker)
                          for w in info.get("words") or [] if isinstance(w, dict)]
            words.extend(turn_words)
            turns.append(Piece(text=info.get("text") or "", speaker=speaker,
                               start=turn_words[0].start if turn_words else None,
                               end=turn_words[-1].end if turn_words else None))
        if not turns and not candidates:
            raise TranscriptionFailure("The provider returned no transcript.")
        text = ("\n" if p.diarization else " ").join(t.text.strip() for t in turns if t.text.strip())
        segments = segments_from_words(words) if words else turns
        usage_body = result.get("usageMetadata") or {}
        duration = self._recording_seconds(request, recording)
        usage = TranscriptionUsage(input_duration_seconds=duration,
                                   input_tokens=usage_body.get("promptTokenCount"),
                                   output_tokens=usage_body.get("candidatesTokenCount"),
                                   total_tokens=usage_body.get("totalTokenCount"))
        output = transcript(request, text=text, language=languages[0] if languages else None, duration=duration,
                            segments=segments, words=words)
        return output, usage
