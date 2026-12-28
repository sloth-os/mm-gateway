"""Abstract provider interfaces.

The gateway talks to providers only through these protocols, so adding a new
provider never touches the HTTP layer or the translators. Capabilities are
modelled separately — ``ImageProvider``, ``VideoProvider``, ``MusicProvider``,
``AudioProvider`` (speech) and ``TranscriptionProvider`` (speech-to-text) —
because not every provider supports all of them (e.g. FLUX is image-only). A
provider class may implement any subset.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from mm_gateway.schemas.image import UnifiedImageRequest, UnifiedImageTask
from mm_gateway.schemas.music import UnifiedMusicRequest, UnifiedMusicTask
from mm_gateway.schemas.video import UnifiedVideoRequest, UnifiedVideoTask
from mm_gateway.schemas.audio import (
    UnifiedAudioRequest, UnifiedAudioTask, UnifiedVoiceDesignRequest, UnifiedVoiceRequest, UnifiedVoiceTask,
)
from mm_gateway.schemas.transcription import UnifiedTranscriptionRequest, UnifiedTranscriptionTask


class Provider(ABC):
    """Base class for all providers.

    Subclasses declare ``name`` and the model ids they support, and implement
    whichever capability protocols apply. Construction receives the resolved
    ``BackendConfig``; a provider should raise ``ProviderNotConfiguredError``
    in ``__init__`` if it cannot operate with the given credentials, so the
    registry can skip it.
    """

    name: ClassVar[str] = ""
    # Human-readable list of model ids this provider accepts, for /models and docs.
    image_models: ClassVar[list[str]] = []
    video_models: ClassVar[list[str]] = []
    music_models: ClassVar[list[str]] = []
    audio_models: ClassVar[list[str]] = []
    transcription_models: ClassVar[list[str]] = []

    def __init__(self, backend: Any):
        self.backend = backend

    def _limited_to(self, modality: str) -> bool:
        """Whether the backend's ``audio_only`` / ``transcription_only`` setting lets it serve ``modality``.

        ``audio_only`` keeps the audio services (speech, voices and transcription); ``transcription_only`` keeps
        transcription alone.
        """
        extra = self.backend.extra
        if extra.get("transcription_only"):
            return modality == "transcription"
        if extra.get("audio_only"):
            return modality in ("audio", "transcription")
        return True

    @property
    def supports_image(self) -> bool:
        return isinstance(self, ImageProvider) and self._limited_to("image")

    @property
    def supports_video(self) -> bool:
        return isinstance(self, VideoProvider) and self._limited_to("video")

    @property
    def supports_music(self) -> bool:
        return isinstance(self, MusicProvider) and self._limited_to("music")

    @property
    def supports_audio(self) -> bool:
        return isinstance(self, AudioProvider) and self._limited_to("audio")

    @property
    def supports_transcription(self) -> bool:
        return isinstance(self, TranscriptionProvider) and self._limited_to("transcription")


class ImageProvider(Provider):
    @abstractmethod
    async def create_image_task(
        self, request: UnifiedImageRequest, *, sync: bool | None = None,
    ) -> UnifiedImageTask:
        """Submit an image generation task; return a handle the gateway can poll.

        For synchronous providers (OpenAI, Imagen, Stability, xAI, Volcengine,
        FLUX) the adapter mints a synthetic in-memory task id and runs the
        blocking call on the first poll, so the create/poll surface is uniform.

        ``sync`` carries the front-end's resolved sync/async intent (``wait=true``
        or the ``image_sync_default`` setting → ``True``). Providers that expose
        both a synchronous inline API and a native async task API (DashScope) use
        it to pick; providers with a single path ignore it.
        """
        ...

    @abstractmethod
    async def get_image_task(self, task_id: str) -> UnifiedImageTask:
        """Poll a previously submitted task by its provider-local id."""
        ...


class VideoProvider(Provider):
    @abstractmethod
    async def create_video_task(self, request: UnifiedVideoRequest) -> UnifiedVideoTask:
        """Submit a video generation task; return a handle the gateway can poll."""
        ...

    @abstractmethod
    async def get_video_task(self, task_id: str) -> UnifiedVideoTask:
        """Poll a previously submitted task by its provider-local id."""
        ...


class MusicProvider(Provider):
    @abstractmethod
    async def create_music_task(self, request: UnifiedMusicRequest) -> UnifiedMusicTask:
        """Submit a music generation task; return a handle the gateway can poll."""
        ...

    @abstractmethod
    async def get_music_task(self, task_id: str) -> UnifiedMusicTask:
        """Poll a previously submitted task by its provider-local id."""
        ...


class AudioProvider(Provider):
    @abstractmethod
    async def create_audio_task(self, request: UnifiedAudioRequest) -> UnifiedAudioTask:
        """Accept a speech request without waiting for synthesis."""
        ...

    @abstractmethod
    async def get_audio_task(self, task_id: str) -> UnifiedAudioTask:
        ...

    def audio_request_error(
        self, request: UnifiedAudioRequest | UnifiedVoiceRequest | UnifiedVoiceDesignRequest, model: str,
    ) -> str | None:
        """Pure preflight used by both routing and estimates; None means supported."""
        return None

    def voice_presets(self) -> dict[str, str]:
        """Gateway preset id to provider-local voice id; operators may configure aliases."""
        return {}


class VoiceProvider(AudioProvider):
    """Makes reusable voices: by cloning a recording, by design from a description, or both."""

    @abstractmethod
    async def get_voice_task(self, task_id: str) -> UnifiedVoiceTask:
        ...


class VoiceCloneProvider(VoiceProvider):
    @abstractmethod
    async def create_voice_task(self, request: UnifiedVoiceRequest) -> UnifiedVoiceTask:
        ...


class VoiceDesignProvider(VoiceProvider):
    # Named audio models for /v1/voices/designs, separate from speech and cloning.
    voice_design_models: ClassVar[list[str]] = []

    @property
    def voice_design_allowlist(self) -> list[str] | None:
        """An empty list disables design. Omission preserves legacy pins and provider defaults."""
        selected = (self.backend.models or {}).get("voice_design")
        if selected is None and (pinned := self.backend.extra.get("voice_design_model")):
            return [pinned]
        return selected

    @property
    def active_voice_design_models(self) -> list[str]:
        """An explicit design selection works even on a backend with no speech models."""
        if not self.supports_audio:
            return []
        models = self.backend.models
        if models is not None and "voice_design" not in models and not models.get("audio"):
            # Older allowlists with no audio (including {}) have all audio services off.
            return []
        selected = self.voice_design_allowlist
        return self.voice_design_models if selected is None else selected

    @abstractmethod
    async def create_voice_design_task(self, request: UnifiedVoiceDesignRequest) -> UnifiedVoiceTask:
        """Accept a voice design without waiting for it."""
        ...


class TranscriptionProvider(Provider):
    """Speech-to-text: a recording in, its transcript out."""

    @abstractmethod
    async def create_transcription_task(self, request: UnifiedTranscriptionRequest) -> UnifiedTranscriptionTask:
        """Accept a transcription without waiting for it."""
        ...

    @abstractmethod
    async def get_transcription_task(self, task_id: str) -> UnifiedTranscriptionTask:
        ...

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        """Pure preflight used by both routing and estimates; None means supported."""
        return None
