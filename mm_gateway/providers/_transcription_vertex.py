"""Vertex AI (the Gemini platform) speech-to-text, by asking a Gemini model to transcribe.

Vertex offers no transcription model of its own (Gemini Transcribe is a Gemini API model, and Cloud Speech-to-Text's
Chirp is a separate API with its own enablement and client): Google documents transcription on Vertex as audio
understanding. The gateway sends the recording inline (up to 256 MB a file) with instructions and a JSON schema
(structured output) for the transcript's segments; ``audioTimestamp`` makes the model time them. Speaker labels, a
context prompt, key terms and a speaker count are all instructions, so their quality is the model's; words are not
timed. A transcript must fit the model's output (tens of thousands of tokens), so the gateway takes recordings of up
to two hours.
"""

from __future__ import annotations

from google.genai import types

from mm_gateway.providers._transcription import (
    TranscriptionFailure, TranscriptionTaskMixin, prompted_instructions, prompted_transcript, read_recording,
    transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

MAX_BYTES = 256 * 1024 * 1024
MAX_SECONDS = 2 * 3600
_FORMATS = {"aac", "flac", "mp3", "m4a", "mpeg", "mp4", "ogg", "opus", "pcm", "wav", "webm"}
_MIME = {"aac": "audio/aac", "flac": "audio/flac", "mp3": "audio/mp3", "m4a": "audio/m4a", "mpeg": "audio/mpeg",
         "mp4": "audio/mp4", "ogg": "audio/ogg", "opus": "audio/ogg", "pcm": "audio/pcm", "wav": "audio/wav",
         "webm": "audio/webm"}

_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "language": {"type": "STRING", "description": "ISO 639-1 code of the main language spoken."},
        "segments": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "start_seconds": {"type": "NUMBER"},
                    "end_seconds": {"type": "NUMBER"},
                    "speaker": {"type": "STRING"},
                    "text": {"type": "STRING"},
                },
                "required": ["text"],
            },
        },
    },
    "required": ["segments"],
}


class VertexTranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"]

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        if request.parameters.timestamps == "word":
            return "This model times segments, not words."
        if request.audio_mime and RECORDING_EXTENSIONS.get(request.audio_mime) not in _FORMATS:
            return "This model takes AAC, FLAC, MP3, M4A, MPEG, MP4, Ogg, PCM, WAV or WebM recordings."
        if request.audio_seconds is not None and request.audio_seconds > MAX_SECONDS:
            return "This model transcribes recordings of up to two hours."
        return None

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        recording = await read_recording(request, max_bytes=MAX_BYTES, limit_label="256 MB",
                                         proxy_url=self.backend.extra.get("outbound_proxy"))
        extension = RECORDING_EXTENSIONS.get(recording.mime)
        if extension not in _FORMATS:
            raise TranscriptionFailure(
                "This model takes AAC, FLAC, MP3, M4A, MPEG, MP4, Ogg, PCM, WAV or WebM recordings.")
        if recording.seconds is not None and recording.seconds > MAX_SECONDS:
            raise TranscriptionFailure("This model transcribes recordings of up to two hours.")
        config = types.GenerateContentConfig(
            temperature=0, response_mime_type="application/json", response_schema=_SCHEMA,
            audio_timestamp=bool(p.timestamps) or None,
        )
        contents = [types.Content(role="user", parts=[
            types.Part.from_bytes(data=recording.blob, mime_type=_MIME[extension]),
            types.Part.from_text(text=prompted_instructions(request)),
        ])]
        response = await self._client_transcription.aio.models.generate_content(
            model=request.model, contents=contents, config=config)
        segments, language = prompted_transcript(response.text)
        usage_body = getattr(response, "usage_metadata", None)
        duration = self._recording_seconds(request, recording)
        usage = TranscriptionUsage(
            input_duration_seconds=duration,
            input_tokens=getattr(usage_body, "prompt_token_count", None),
            output_tokens=getattr(usage_body, "candidates_token_count", None),
            total_tokens=getattr(usage_body, "total_token_count", None),
        )
        text = ("\n" if p.diarization else " ").join(s.text.strip() for s in segments if s.text.strip())
        output = transcript(request, text=text, language=language, duration=duration, segments=segments)
        return output, usage
