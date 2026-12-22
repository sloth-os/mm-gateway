"""Ready voices, kept on disk so their ids outlive the gateway process.

A task is polled for minutes; a cloned or designed voice is an identity its owner goes on using for months, and only
the gateway knows which native voice and which account its ``voice_...`` id stands for. Each ready voice is one entry
of a private JSON file, replaced atomically, that one gateway process owns
(docs/design/audio.md#voices-outlive-the-gateway).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mm_gateway.config import Settings
from mm_gateway.core.exceptions import ConfigError
from mm_gateway.observability.logging import get_logger
from mm_gateway.observability.metrics import STORE as METRICS
from mm_gateway.schemas.audio import UnifiedVoiceTask
from mm_gateway.secrets import atomic_write
from mm_gateway.tasks.store import TaskRecord

log = get_logger("voices")


class KeptVoice(BaseModel):
    """A ready voice: its public record (owner, metadata, idempotency) and what speaking with it needs."""

    model_config = ConfigDict(extra="forbid")

    record: TaskRecord
    # Without the preview: the sample was for choosing the voice, and would make the file many times larger.
    voice: UnifiedVoiceTask


class _VoicesFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    voices: list[KeptVoice] = Field(default_factory=list)


def voices_path(settings: Settings) -> Path | None:
    """``VOICES_STATE_PATH``, else ``voices.json`` beside the management configuration, else nowhere."""
    if settings.voices_state_path:
        return Path(settings.voices_state_path)
    if settings.management_config_path:
        return Path(settings.management_config_path).with_name("voices.json")
    return None


class VoiceStore:
    """The ready voices and their file. Without a path nothing is kept, and voices last as long as the process."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._voices: dict[str, KeptVoice] = {}
        self._write_lock = asyncio.Lock()
        self._writes: set[asyncio.Task[None]] = set()
        if path is not None and path.exists():
            try:
                kept = _VoicesFile.model_validate_json(path.read_text(encoding="utf-8")).voices
            except (OSError, ValueError) as exc:
                # Starting without them would let the next new voice overwrite every one the file holds.
                detail = f"{exc.error_count()} invalid field(s)" if isinstance(exc, ValidationError) else str(exc)
                raise ConfigError(f"The voices file {path} cannot be read: {detail}. Restore it, or move it away to "
                                  "start without the voices it holds.") from None
            self._voices = {voice.record.task_id: voice for voice in kept}

    def voices(self) -> list[KeptVoice]:
        return list(self._voices.values())

    def keep(self, record: TaskRecord, voice: UnifiedVoiceTask) -> None:
        """Keep a ready voice; the file is written in the background, after any write already under way."""
        if self.path is None:
            return
        self._voices[record.task_id] = KeptVoice(record=record, voice=voice.model_copy(update={"preview": None}))
        write = asyncio.create_task(self._write(record), name=f"mm-gateway:keep-voice:{record.task_id}")
        self._writes.add(write)
        write.add_done_callback(self._writes.discard)

    async def _write(self, record: TaskRecord) -> None:
        async with self._write_lock:
            # Everything kept so far, so a voice an earlier write could not save is in this one.
            text = _VoicesFile(voices=self.voices()).model_dump_json(indent=2, exclude_none=True) + "\n"
            try:
                await asyncio.to_thread(atomic_write, self.path, text)
            except OSError as exc:
                METRICS.inc_counter("gateway_voices_saved_total", result="failed")
                log.error("voice_not_saved", voice=record.task_id, backend=record.provider, path=str(self.path),
                          error=str(exc))
                return
        METRICS.inc_counter("gateway_voices_saved_total", result="ok")
        log.info("voice_saved", voice=record.task_id, backend=record.provider, voices=len(self._voices))

    async def aclose(self) -> None:
        """Finish the writes under way, so a voice that was ready before the shutdown is kept."""
        if self._writes:
            await asyncio.gather(*self._writes, return_exceptions=True)


__all__ = ["KeptVoice", "VoiceStore", "voices_path"]
