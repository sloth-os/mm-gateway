"""Canonical speech, voice-clone and voice-design requests; private voice affinity stays internal."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from mm_gateway.schemas.api import (
    AudioOutput, AudioParameters, TaskStatus, VoiceConsent, VoiceDesignParameters, VoiceParameters, VoiceSampleInput,
)


class UnifiedAudioRequest(BaseModel):
    model: str
    text: str
    parameters: AudioParameters = Field(default_factory=AudioParameters)
    provider: str | None = None
    # Resolved only by the gateway after authorizing the voice resource.
    native_voice_id: str | None = None
    voice_backend: str | None = None
    voice_account: str | None = None
    # A voice bound to the one speech model it was made for (DashScope's target_model).
    voice_model: str | None = None


class UnifiedVoiceRequest(BaseModel):
    model: str
    samples: list[VoiceSampleInput]
    parameters: VoiceParameters
    consent: VoiceConsent
    provider: str | None = None

    def sample_parts(self) -> list[VoiceSampleInput]:
        """The recordings of the speaker (not the prompt clip)."""
        return [part for part in self.samples if part.role == "sample"]

    def prompt_part(self) -> VoiceSampleInput | None:
        """The short prompt clip with its transcript, if the request has one."""
        return next((part for part in self.samples if part.role == "prompt"), None)


class UnifiedVoiceDesignRequest(BaseModel):
    """A voice made from a description rather than a recording."""

    model: str
    description: str
    parameters: VoiceDesignParameters
    provider: str | None = None


class AudioUsage(BaseModel):
    cost: float | None = None
    input_characters: int | None = None
    duration_seconds: float | None = None


class UnifiedAudioTask(BaseModel):
    task_id: str
    provider: str
    model: str
    status: TaskStatus
    outputs: list[AudioOutput] = Field(default_factory=list)
    error: str | None = None
    usage: AudioUsage | None = None
    routing: dict[str, Any] | None = None
    created_at: int | None = None
    completed_at: int | None = None


class UnifiedVoiceTask(BaseModel):
    task_id: str
    provider: str
    model: str
    name: str
    status: TaskStatus
    kind: Literal["cloned", "designed"] = "cloned"
    # Never serialized into the public response.
    native_voice_id: str | None = None
    account_id: str = "default"
    # The only speech model that can use the voice, when its provider binds one.
    voice_model: str | None = None
    preview: AudioOutput | None = None
    verification_required: bool = False
    error: str | None = None
    usage: AudioUsage | None = None
    routing: dict[str, Any] | None = None
    created_at: int | None = None
    completed_at: int | None = None
