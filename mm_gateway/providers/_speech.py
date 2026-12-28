"""Single-execution speech tasks and authenticated REST transport for adapters."""

from __future__ import annotations

import asyncio
import base64
import math
import re
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from mm_gateway.core.base import AudioProvider, VoiceCloneProvider, VoiceDesignProvider
from mm_gateway.core.exceptions import ProviderRequestError, ValidationError
from mm_gateway.observability.logging import get_logger
from mm_gateway.providers._http import _map_status, make_client
from mm_gateway.schemas.api import AudioOutput, SpokenWord
from mm_gateway.schemas.audio import (
    AudioUsage, UnifiedAudioRequest, UnifiedAudioTask, UnifiedVoiceDesignRequest, UnifiedVoiceRequest,
    UnifiedVoiceTask,
)

log = get_logger("provider.speech")
MIME_TYPES = {"mp3": "audio/mpeg", "wav": "audio/wav", "pcm": "audio/pcm",
              "flac": "audio/flac", "opus": "audio/ogg", "aac": "audio/aac"}


def inline_audio(blob: bytes, fmt: str, **details: Any) -> AudioOutput:
    if not blob:
        raise ProviderRequestError("Speech provider returned empty audio.")
    mime = MIME_TYPES[fmt]
    return AudioOutput(uri=f"data:{mime};base64,{base64.b64encode(blob).decode()}",
                       mime_type=mime, **details)


def sniff_audio_mime(blob: bytes) -> str:
    """The container of encoded audio bytes, from their magic number (MP3 when nothing else matches)."""
    if blob[:4] == b"RIFF" and blob[8:12] == b"WAVE":
        return "audio/wav"
    if blob[:4] == b"fLaC":
        return "audio/flac"
    if blob[:4] == b"OggS":
        return "audio/ogg"
    if blob[4:8] == b"ftyp":
        return "audio/mp4"
    return "audio/mpeg"


def preview_audio(blob: bytes, mime_type: str | None = None, **details: Any) -> AudioOutput:
    """A voice preview carried inline; the type is the provider's when it names one, else sniffed."""
    if not blob:
        raise ProviderRequestError("Voice provider returned an empty preview.")
    mime = (mime_type or "").split(";", 1)[0].strip().lower() or sniff_audio_mime(blob)
    if not mime.startswith("audio/"):
        mime = sniff_audio_mime(blob)
    return AudioOutput(uri=f"data:{mime};base64,{base64.b64encode(blob).decode()}", mime_type=mime, **details)


def spoken_words(pieces: Iterable[tuple[str, float, float]]) -> list[SpokenWord]:
    """Words from the timed pieces of a text, in order: single characters, or a provider's own tokens.

    A word is a run of characters without white space, from the start of its first piece to the end of its last, so
    punctuation stays with the word it touches and a line of Chinese or Japanese is one word. ``(text, start, end)``
    are in seconds; a time that is not a finite number raises.
    """
    words: list[SpokenWord] = []
    text, started, ended = "", 0.0, 0.0

    def close() -> None:
        nonlocal text
        if text:
            words.append(SpokenWord(text=text, start_seconds=round(started, 3), end_seconds=round(ended, 3)))
        text = ""

    for piece, start, end in pieces:
        start, end = float(start), float(end)
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError("a word's time must be a finite number")
        for character in piece:
            if character.isspace():
                close()
                continue
            if not text:
                started = start
            text += character
            ended = end
    close()
    return words


@dataclass
class CreatedVoice:
    """What an adapter's ``_clone``/``_design`` made. ``_clone`` may still return ``(native_id, verify)``."""

    native_voice_id: str | None
    verification_required: bool = False
    preview: AudioOutput | None = None
    usage: AudioUsage | None = None
    # The one speech model the voice works with, when the provider binds it to one.
    voice_model: str | None = None
    # False while the provider still prepares the voice it accepted (Fish Audio trains a new voice model): the task
    # stays running and the background monitor observes ``_voice_state`` until the voice is ready or has failed.
    ready: bool = True


class SpeechAudioTaskMixin(AudioProvider):
    """Each adapter/account owns its tasks. Failed synthesis is never re-issued."""

    default_voice = ""
    default_speech_base = ""

    def voice_presets(self) -> dict[str, str]:
        configured = self.backend.extra.get("voice_presets", {})
        if not isinstance(configured, dict) or any(
            not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", key)
            or key.startswith("voice_")
            or not isinstance(value, str) or not value for key, value in configured.items()
        ):
            raise ValueError("voice_presets must map gateway preset names to native voice ids; voice_ is reserved")
        return {"default": self.default_voice, **configured}

    def _voice_id(self, request: UnifiedAudioRequest) -> str:
        return request.native_voice_id or self.voice_presets()[request.parameters.voice]

    def _state(self) -> dict[str, dict[str, Any]]:
        if "_speech_tasks" not in self.__dict__:
            self._speech_tasks: dict[str, dict[str, Any]] = {}
        return self._speech_tasks

    def _speech_headers(self, api_key: str) -> dict[str, str]:
        if self.name == "elevenlabs":
            return {"xi-api-key": api_key}
        return {"Authorization": f"Bearer {api_key}"}

    def _speech_base(self, *, design: bool = False) -> str:
        """Speech calls go to ``audio_base_url``; voice design to ``voice_design_base_url`` when one is set."""
        extra = self.backend.extra
        if design and extra.get("voice_design_base_url"):
            return extra["voice_design_base_url"]
        return extra.get("audio_base_url") or self.backend.base_url or self.default_speech_base

    async def _speech_request(self, path: str, *, method: str = "POST", design: bool = False,
                              **kwargs: Any) -> httpx.Response:
        """One upstream call. ``design`` uses the backend's voice-design endpoint and key, when configured
        (``extra.voice_design_base_url`` / ``extra.voice_design_api_key``); they must reach the same upstream
        account as speech, or the designed voice cannot be spoken."""
        api_key = (self.backend.extra.get("voice_design_api_key") if design else None) or self.backend.api_key
        try:
            async with make_client(self._speech_base(design=design), headers=self._speech_headers(api_key),
                                   timeout=240, proxy_url=self.backend.extra.get("outbound_proxy")) as client:
                request = client.build_request(method, path, **kwargs)
                # httpx multipart bodies are streaming even when their source
                # is bytes. Materialize before the shared logging hook reads
                # request.content (sample uploads are already bounded).
                await request.aread()
                response = await client.send(request)
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Speech transport failed: {exc}", provider=self.name) from exc
        if response.status_code >= 400:
            raise ProviderRequestError(f"Speech upstream returned {response.status_code}", provider=self.name,
                                       status_code=_map_status(response.status_code))
        return response

    async def _read_words(self, source: Any) -> list[SpokenWord]:
        """Adapters that can time words read them from their provider's answer; what they cannot read raises."""
        raise NotImplementedError

    async def _word_timings(self, source: Any) -> list[SpokenWord] | None:
        """The words of speech that is already made, and paid for: timings that cannot be read are logged and left
        out, and never fail the task (docs/design/audio.md#word-timings)."""
        reason = "none returned"
        try:
            if words := await self._read_words(source):
                return words
        except Exception as exc:  # noqa: BLE001 - see above
            reason = type(exc).__name__
        log.warning("speech_timestamps_missing", provider=self.name, reason=reason)
        return None

    def _validate_request(self, request: UnifiedAudioRequest | UnifiedVoiceRequest | UnifiedVoiceDesignRequest) -> None:
        if reason := self.audio_request_error(request, request.model):
            raise ValidationError(reason)

    async def create_audio_task(self, request: UnifiedAudioRequest) -> UnifiedAudioTask:
        self._validate_request(request)
        task = UnifiedAudioTask(task_id=f"speech-{uuid.uuid4().hex}", provider=self.name,
                                model=request.model, status="pending", created_at=int(time.time()))
        self._state()[task.task_id] = {"request": request.model_copy(deep=True), "task": task, "lock": asyncio.Lock()}
        return task.model_copy(deep=True)

    @staticmethod
    def _voice_error(task: UnifiedVoiceTask) -> str:
        return "Voice design failed." if task.kind == "designed" else "Voice cloning failed."

    async def _make_voice(self, request: UnifiedVoiceRequest | UnifiedVoiceDesignRequest) -> CreatedVoice:
        made = await (self._design(request) if isinstance(request, UnifiedVoiceDesignRequest)
                      else self._clone(request))
        return made if isinstance(made, CreatedVoice) else CreatedVoice(*made)

    async def _observe(self, task_id: str, kind: type) -> UnifiedAudioTask | UnifiedVoiceTask:
        record = self._state().get(task_id)
        if record is None or not isinstance(record["task"], kind):
            raise ProviderRequestError("Speech task not found", provider=self.name, status_code=404)
        async with record["lock"]:
            task = record["task"]
            if task.status in {"succeeded", "failed"}:
                return task.model_copy(deep=True)
            if isinstance(task, UnifiedVoiceTask) and task.native_voice_id and "ready_by" in record:
                # The voice exists upstream: observe its preparation, never make it again.
                state = await self._voice_state(task.native_voice_id)
                if state == "ready":
                    record.pop("ready_by")
                    if not task.verification_required:
                        task.status = "succeeded"
                elif state == "failed" or time.monotonic() > record["ready_by"]:
                    log.warning("voice_preparation_failed", provider=self.name, task_id=task_id, state=state)
                    task.status, task.error = "failed", self._voice_error(task)
                if task.status in {"succeeded", "failed"}:
                    task.completed_at = int(time.time())
                return task.model_copy(deep=True)
            if isinstance(task, UnifiedVoiceTask) and task.native_voice_id and task.verification_required:
                task.verification_required = await self._verification_required(task.native_voice_id)
                if not task.verification_required:
                    task.status = "succeeded"
                    task.completed_at = int(time.time())
                return task.model_copy(deep=True)
            task.status = "running"
            try:
                if isinstance(task, UnifiedAudioTask):
                    task.outputs, task.usage = await self._synthesize(record["request"])
                    if not task.outputs:
                        raise ProviderRequestError("Speech provider returned no outputs", provider=self.name)
                else:
                    made = await self._make_voice(record["request"])
                    if not made.native_voice_id:
                        raise ProviderRequestError("The provider returned no voice id", provider=self.name)
                    task.native_voice_id, task.verification_required = made.native_voice_id, made.verification_required
                    task.preview, task.voice_model = made.preview, made.voice_model
                    if made.usage is not None:
                        task.usage = made.usage
                    if not made.ready:
                        record["ready_by"] = time.monotonic() + self.voice_ready_timeout
                waiting = isinstance(task, UnifiedVoiceTask) and (task.verification_required or "ready_by" in record)
                task.status = "running" if waiting else "succeeded"
            except Exception as exc:
                log.warning("speech_task_failed", provider=self.name, task_id=task_id, error=str(exc))
                task.status = "failed"
                if isinstance(task, UnifiedAudioTask):
                    task.error = "Speech generation failed."
                else:
                    task.error = self._voice_error(task)
            if task.status in {"succeeded", "failed"}:
                task.completed_at = int(time.time())
            record.pop("request", None)
            return task.model_copy(deep=True)

    async def get_audio_task(self, task_id: str) -> UnifiedAudioTask:
        return await self._observe(task_id, UnifiedAudioTask)


class _VoiceTaskMixin(SpeechAudioTaskMixin):
    """Reusable voices made once in the background, whichever way they are made."""

    # How long a voice the provider is still preparing (``CreatedVoice.ready`` False) may take before the task fails.
    voice_ready_timeout = 600.0

    async def _verification_required(self, native_voice_id: str) -> bool:
        """Adapters that require upstream verification observe it without re-cloning."""
        return True

    async def _voice_state(self, native_voice_id: str) -> Literal["ready", "preparing", "failed"]:
        """Adapters whose voices need preparing (``CreatedVoice.ready`` False) observe it without making it again."""
        return "ready"

    def _accept_voice(self, request: UnifiedVoiceRequest | UnifiedVoiceDesignRequest) -> UnifiedVoiceTask:
        self._validate_request(request)
        designed = isinstance(request, UnifiedVoiceDesignRequest)
        task = UnifiedVoiceTask(task_id=f"{'design' if designed else 'clone'}-{uuid.uuid4().hex}", provider=self.name,
                                model=request.model, name=request.parameters.name, status="pending",
                                kind="designed" if designed else "cloned",
                                account_id=self.backend.extra.get("__account_id", "default"),
                                created_at=int(time.time()))
        self._state()[task.task_id] = {"request": request.model_copy(deep=True), "task": task, "lock": asyncio.Lock()}
        return task.model_copy(deep=True)

    async def get_voice_task(self, task_id: str) -> UnifiedVoiceTask:
        return await self._observe(task_id, UnifiedVoiceTask)


class SpeechTaskMixin(_VoiceTaskMixin, VoiceCloneProvider):
    """Speech task execution with reusable voice creation and verification."""

    async def create_voice_task(self, request: UnifiedVoiceRequest) -> UnifiedVoiceTask:
        return self._accept_voice(request)


class SpeechDesignMixin(_VoiceTaskMixin, VoiceDesignProvider):
    """Voices designed from a description; ``_design`` runs once, in the background."""

    def _voice_design_model(self, requested: str, default: str | None = None) -> str | None:
        """Honor a named design ID, or map a speech ID to its usual enabled design."""
        allowed = self.voice_design_allowlist
        if allowed is None:
            # Some native APIs (MiniMax, Google) take no model field by default.
            return requested if default is not None and requested in self.voice_design_models else default
        if requested in allowed:
            return requested
        return default if default in allowed else allowed[0]

    async def create_voice_design_task(self, request: UnifiedVoiceDesignRequest) -> UnifiedVoiceTask:
        if self.voice_design_allowlist == []:
            raise ValidationError("Voice design is disabled on this backend.")
        return self._accept_voice(request)

    async def _design(self, request: UnifiedVoiceDesignRequest) -> CreatedVoice:
        raise NotImplementedError
