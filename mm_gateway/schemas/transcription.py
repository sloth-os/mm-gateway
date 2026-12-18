"""Canonical transcription (speech-to-text) requests and tasks."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from mm_gateway.schemas.api import TaskStatus, TranscriptionOutput, TranscriptionParameters


class UnifiedTranscriptionRequest(BaseModel):
    model: str
    # The recording: an HTTP(S) URL or a base64 data URI.
    audio_uri: str
    parameters: TranscriptionParameters = Field(default_factory=TranscriptionParameters)
    provider: str | None = None
    # What the gateway knows of the recording before any provider reads it: its length (declared by the client, or
    # measured from an inline recording), and an inline recording's size and media type.
    audio_seconds: float | None = None
    audio_bytes: int | None = None
    audio_mime: str | None = None

    @property
    def inline(self) -> bool:
        return self.audio_uri[:5].lower() == "data:"


class TranscriptionUsage(BaseModel):
    cost: float | None = None
    # Seconds of audio transcribed, what most providers bill.
    input_duration_seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class UnifiedTranscriptionTask(BaseModel):
    task_id: str
    provider: str
    model: str
    status: TaskStatus
    outputs: list[TranscriptionOutput] = Field(default_factory=list)
    error: str | None = None
    usage: TranscriptionUsage | None = None
    routing: dict[str, Any] | None = None
    created_at: int | None = None
    completed_at: int | None = None


__all__ = ["TranscriptionUsage", "UnifiedTranscriptionRequest", "UnifiedTranscriptionTask"]
