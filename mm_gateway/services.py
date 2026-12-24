"""Service layer — orchestrates a request end-to-end.

This is the seam between the HTTP front-end and the provider back-end. Routes
hand it a unified request (already translated from whichever front-end shape
arrived); the service plans the route with auto mode (candidates, fit,
lifecycle, price, budget, ranking — :mod:`mm_gateway.auto_mode`), attempts the
candidates best-first, and hands the accepted task to the background monitor,
which settles its cost in the ledger when it finishes. Keeping this logic out
of the route handler keeps the route testable and lets a CLI or worker reuse
the same path.

Media generation, voice cloning and transcription share one flow (:class:`_GenerationService`); the
subclasses only name their provider capability and native create/get calls.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import time
from typing import Any, Generic, TypeVar

from mm_gateway.auto_mode import (
    Candidate,
    execute_plan,
    is_auto,
    plan_route,
    resolve_policy,
    settlement,
)
from mm_gateway.billing import CostLedger
from mm_gateway.config import KeyConfig
from mm_gateway.core.base import (
    AudioProvider, ImageProvider, MusicProvider, TranscriptionProvider, VideoProvider, VoiceCloneProvider,
    VoiceDesignProvider, VoiceProvider,
)
from mm_gateway.core.exceptions import GatewayError, TaskNotFoundError, ValidationError
from mm_gateway.best_effort import Adjustment, adapt_request
from mm_gateway.observability.logging import get_logger
from mm_gateway.observability.metrics import timed
from mm_gateway.observability.resources import Observation
from mm_gateway.registry import Registry
from mm_gateway.schemas.image import UnifiedImageRequest, UnifiedImageTask
from mm_gateway.schemas.music import UnifiedMusicRequest, UnifiedMusicTask
from mm_gateway.schemas.video import UnifiedVideoRequest, UnifiedVideoTask
from mm_gateway.schemas.audio import (
    UnifiedAudioRequest, UnifiedAudioTask, UnifiedVoiceDesignRequest, UnifiedVoiceRequest, UnifiedVoiceTask,
)
from mm_gateway.schemas.transcription import UnifiedTranscriptionRequest, UnifiedTranscriptionTask
from mm_gateway.tasks.store import TaskRecord, TaskStore
from mm_gateway.tasks.supervisor import AsyncTaskSupervisor
from mm_gateway.tasks.voices import VoiceStore

log = get_logger("service")

TaskT = TypeVar("TaskT", UnifiedImageTask, UnifiedVideoTask, UnifiedMusicTask, UnifiedAudioTask, UnifiedVoiceTask,
                UnifiedTranscriptionTask)

_TERMINAL = ("succeeded", "failed", "cancelled", "expired")


def _is_auto(model: str | None) -> bool:
    """True when the caller left model selection to the gateway (auto-routing)."""
    return is_auto(model)


class _GenerationService(Generic[TaskT]):
    """Plan → attempt → monitor → settle, shared by generation and cloning."""

    modality: str = ""
    task_modality: str = ""
    provider_type: type = object

    def __init__(self, registry: Registry, *, max_sync_wait: float, poll_interval: float,
                 sync_default: bool, ledger: CostLedger | None = None):
        self.registry = registry
        self.max_sync_wait = max_sync_wait
        self.poll_interval = poll_interval
        self.sync_default = sync_default
        # One ledger per gateway: create_app shares it across the modalities.
        self.ledger = ledger if ledger is not None else CostLedger()
        self.task_modality = self.task_modality or self.modality
        self._supervisor = AsyncTaskSupervisor[TaskT](self.task_modality, poll_interval=poll_interval)
        self._plugin_pins = {}

    # -- modality hooks ------------------------------------------------------ #

    async def _create_task(self, provider: Any, request: Any, *, sync: bool) -> TaskT:
        raise NotImplementedError

    async def _get_task(self, provider: Any, task_id: str) -> TaskT:
        raise NotImplementedError

    def _task_finished(self, backend: str, task: TaskT) -> None:
        """Called once with a task's last state, after its cost is settled."""

    # -- create -------------------------------------------------------------- #

    async def create(self, request: Any, **kwargs: Any) -> TaskT:
        plugins = getattr(self.registry, "plugins", None)
        key = kwargs.get("key")
        resources = [("modality", self.task_modality, "")]
        if key is not None:
            resources.append(("key", key.id, ""))
        profile = getattr(kwargs.get("routing"), "profile", None) or kwargs.get("tag")
        if profile in self.registry.settings.routing_profiles:
            resources.append(("profile", profile, ""))
        if request.model in self.registry._aliases:
            resources.append(("alias", request.model, ""))
        with self.registry.activity.start(*resources) as observation:
            if plugins is None:
                return await self._create_routed(request, observation, **kwargs)
            async with plugins.lease_extensions():
                return await self._create_routed(request, observation, **kwargs)

    @asynccontextmanager
    async def _backend_scope(self, provider):
        plugins = getattr(self.registry, "plugins", None)
        if plugins is None:
            yield
        else:
            async with plugins.backend_scope(provider.backend):
                yield

    def _best_effort(self, routed: Any, cand: Candidate, prov: Any) -> tuple[Any, list[Adjustment]]:
        """This attempt's request as its backend can carry it (docs/design/unification.md#best-effort)."""
        limits = self.registry.catalog.limits_for(cand.model, self.modality)
        adapted, adjustments = adapt_request(routed, getattr(prov, "name", None), self.modality, limits)
        if adjustments:
            by_action: dict[str, list[str]] = {"merged": [], "translated": [], "dropped": []}
            for adjustment in adjustments:
                by_action[adjustment.action].append(
                    f"{adjustment.parameter}: {adjustment.detail}" if adjustment.detail else adjustment.parameter
                )
            # An image lost is worth a warning: the result will not be what was asked for
            emit = log.warning if any(a.parameter == "input_images" for a in adjustments) else log.info
            emit("request_adapted", backend=cand.backend, model=cand.model, modality=self.modality, **by_action)
        return adapted, adjustments

    async def _create_routed(
        self,
        request: Any,
        observation: Observation,
        *,
        wait: bool | None = None,
        key: KeyConfig | None = None,
        tag: str | None = None,
        backend_name: str | None = None,
        routing: Any = None,
    ) -> TaskT:
        """Route and create a task (docs/design/auto-mode.md#pipeline).

        ``routing`` is the public :class:`~mm_gateway.schemas.api.RoutingDirective`;
        ``tag`` is the legacy spelling of ``routing.profile``. A pinned model
        without ``routing.fallback`` keeps its single-attempt behaviour.
        """
        want_sync = wait if wait is not None else self.sync_default
        policy = resolve_policy(self.registry.settings, routing, tag=tag)
        plan = plan_route(self.registry, self.ledger, request, key=key, modality=self.modality,
                          policy=policy, backend_name=backend_name)
        plugins = getattr(self.registry, "plugins", None)
        if plugins is not None:
            plan = await plugins.route_plan(plan, request, key)

        # What the backend that served the task could not carry as asked: the last attempt's
        adjustments: list[Adjustment] = []

        async def attempt(cand: Candidate, accept) -> TaskT:
            # Dynamic provider IDs need not be in the configured catalogue.
            # Keep arbitrary caller-supplied names out of dashboard dimensions.
            known = self.registry._modality_models(cand.provider, self.modality)
            model = cand.model if cand.model in known or cand.model in self.registry.settings.catalog_models else "(other)"
            with self.registry.activity.start(
                ("backend", cand.backend, ""),
                ("account", cand.account_id, cand.backend),
                ("model", model, self.modality),
            ) as upstream:
                observation.admitted = upstream.admitted = True
                return await submit(cand, accept, upstream)

        async def submit(cand: Candidate, accept, upstream: Observation) -> TaskT:
            prov = cand.provider
            if not isinstance(prov, self.provider_type):
                raise GatewayError(
                    f"Backend '{cand.backend}' does not support {self.modality} generation.",
                    code="unsupported_feature", status_code=400,
                )
            routed = request.model_copy(update={"model": cand.model, "provider": cand.backend})
            routed, adjustments[:] = self._best_effort(routed, cand, prov)
            async with self._backend_scope(prov):
                try:
                    with timed(cand.backend, self.task_modality):
                        task = await self._create_task(prov, routed, sync=want_sync)
                except GatewayError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise GatewayError(f"{self.modality} create failed: {exc}", provider=cand.backend,
                                       code="provider_error", status_code=502) from exc
            # Stamp the owning backend so the poll route can route correctly.
            task.provider = cand.backend
            # Bind the ledger reservation before the task can finish and settle.
            accept(task)
            # Sync-wait on the per-account provider that owns the task, so
            # polling uses the correct credential.
            if want_sync:
                task = await self._await_or_timeout(prov, task)
            self._start_monitor(prov, cand, task, observation, upstream)
            return task

        task, info = await execute_plan(plan, attempt, ledger=self.ledger, key=key)
        if adjustments:
            info = {
                "requested_model": getattr(request, "model", None) or task.model,
                **(info or {}),
                "adjustments": [
                    {"parameter": a.parameter, "action": a.action, "detail": a.detail or None} for a in adjustments
                ],
            }
        task.routing = info
        return task

    # -- observe ------------------------------------------------------------- #

    async def get(self, task_id: str, backend_name: str | None = None) -> TaskT:
        cached = self._supervisor.snapshot(task_id, provider=backend_name)
        if cached is not None:
            return cached
        provider_obj = self._find_provider_for(task_id, backend_name)
        return await self._poll(provider_obj, task_id)

    async def _poll(self, provider_obj: Any, task_id: str) -> TaskT:
        async with self._backend_scope(provider_obj):
            try:
                with timed(provider_obj.name, self.task_modality):
                    task = await self._get_task(provider_obj, task_id)
            except GatewayError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise GatewayError(f"{self.modality} poll failed: {exc}", provider=provider_obj.name,
                                   code="provider_error", status_code=502) from exc
        return task

    def _start_monitor(self, provider_obj: Any, candidate: Candidate, task: TaskT,
                       observation: Observation, upstream: Observation) -> None:
        backend = candidate.backend
        plugins = getattr(self.registry, "plugins", None)
        owner = getattr(provider_obj, "_gateway_plugin_owner", None)
        identity = (backend, task.task_id)
        if owner is not None and identity not in self._plugin_pins:
            owner.users += 1
            self._plugin_pins[identity] = owner
        settle = settlement(self.ledger, self.modality, backend)

        def on_terminal(latest):
            cost = None
            try:
                cost = settle(latest)
                return cost
            finally:
                observation.finish(latest.status == "succeeded", cost=cost)
                upstream.finish(latest.status == "succeeded", cost=cost)
                pinned = self._plugin_pins.pop(identity, None)
                if pinned is not None:
                    asyncio.create_task(plugins.release(pinned))
                self._task_finished(backend, latest)

        self._supervisor.start(
            provider=backend,
            account=candidate.account_id,
            started=observation.started,
            task=task,
            poll=lambda: self._poll(provider_obj, task.task_id),
            on_terminal=on_terminal,
        )

    async def aclose(self) -> None:
        await self._supervisor.aclose()
        plugins = getattr(self.registry, "plugins", None)
        for pinned in self._plugin_pins.values():
            await plugins.release(pinned)
        self._plugin_pins.clear()

    async def _await_or_timeout(self, provider: Any, task: TaskT) -> TaskT:
        deadline = time.monotonic() + self.max_sync_wait
        while time.monotonic() < deadline:
            task = await self._poll(provider, task.task_id)
            if task.status in _TERMINAL:
                if task.status in ("failed", "cancelled", "expired") and not task.error:
                    task.error = task.status
                return task
            await asyncio.sleep(self.poll_interval)
        # Timed out waiting — return the latest non-terminal task so the client can keep polling.
        log.info(f"{self.modality}_sync_wait_timeout", task_id=task.task_id, provider=provider.name)
        return task

    def _find_provider_for(self, task_id: str, backend_name: str | None) -> Any:
        lookup = getattr(self.registry, f"{self.modality}_provider")
        if backend_name:
            return lookup(backend_name)
        providers = [p for p in self.registry.providers.values() if isinstance(p, self.provider_type)]
        if len(providers) == 1:
            return providers[0]
        return lookup(getattr(self.registry.settings, f"default_{self.modality}_provider"))


class ImageService(_GenerationService[UnifiedImageTask]):
    """Image requests. Synchronous upstreams (OpenAI, Imagen, Stability, xAI,
    Volcengine, OpenRouter, FLUX) wrap their blocking call as a synthetic
    in-memory task (the first poll runs it); DashScope Wanx is natively async."""

    modality = "image"
    provider_type = ImageProvider

    async def create(self, request: UnifiedImageRequest, **kwargs: Any) -> UnifiedImageTask:
        return await super().create(request, **kwargs)

    async def _create_task(self, provider: ImageProvider, request: UnifiedImageRequest, *,
                           sync: bool) -> UnifiedImageTask:
        return await provider.create_image_task(request, sync=sync)

    async def _get_task(self, provider: ImageProvider, task_id: str) -> UnifiedImageTask:
        return await provider.get_image_task(task_id)


class VideoService(_GenerationService[UnifiedVideoTask]):
    modality = "video"
    provider_type = VideoProvider

    async def create(self, request: UnifiedVideoRequest, **kwargs: Any) -> UnifiedVideoTask:
        return await super().create(request, **kwargs)

    async def _create_task(self, provider: VideoProvider, request: UnifiedVideoRequest, *,
                           sync: bool) -> UnifiedVideoTask:
        return await provider.create_video_task(request)

    async def _get_task(self, provider: VideoProvider, task_id: str) -> UnifiedVideoTask:
        task = await provider.get_video_task(task_id)
        # A video that finished with nothing to show did not succeed, whatever its backend called it
        if task.status == "succeeded" and not task.video_urls:
            task.status = "failed"
            task.error = task.error or "the provider finished with no video"
        return task


class MusicService(_GenerationService[UnifiedMusicTask]):
    """Music requests. ElevenLabs' synchronous stream is wrapped as a synthetic
    in-memory task by its adapter, so the flow is identical to video."""

    modality = "music"
    provider_type = MusicProvider

    async def create(self, request: UnifiedMusicRequest, **kwargs: Any) -> UnifiedMusicTask:
        return await super().create(request, **kwargs)

    async def _create_task(self, provider: MusicProvider, request: UnifiedMusicRequest, *,
                           sync: bool) -> UnifiedMusicTask:
        return await provider.create_music_task(request)

    async def _get_task(self, provider: MusicProvider, task_id: str) -> UnifiedMusicTask:
        return await provider.get_music_task(task_id)


class VoiceService(_GenerationService[UnifiedVoiceTask]):
    """Reusable voices, cloned from a recording or designed from a description.

    Selection uses the audio model catalogue, with a distinct profile (``wants_voice_clone`` /
    ``wants_voice_design``); the planner only offers backends with the capability the request needs.
    """

    modality = "audio"
    task_modality = "voice"
    provider_type = VoiceProvider

    def __init__(self, registry: Registry, *, voice_store: VoiceStore | None = None, **kwargs: Any):
        super().__init__(registry, **kwargs)
        self.voice_store = voice_store or VoiceStore()
        # Records of voices still being made, by the provider task their monitor reports on.
        self._being_made: dict[tuple[str, str], TaskRecord] = {}

    def keep(self, record: TaskRecord) -> None:
        """Keep the voice across restarts once it is ready: now, or when its monitor reports it finished."""
        identity = (record.provider, record.provider_task_id or record.task_id)
        self._being_made[identity] = record
        voice = self._supervisor.snapshot(identity[1], provider=record.provider)
        if voice is not None and voice.status in _TERMINAL:
            self._task_finished(record.provider, voice)

    def _task_finished(self, backend: str, task: UnifiedVoiceTask) -> None:
        # A voice can finish before its record exists; ``keep`` then finds it finished.
        record = self._being_made.pop((backend, task.task_id), None)
        if record is not None and task.status == "succeeded":
            self.voice_store.keep(record, task)

    async def restore(self, task_store: TaskStore) -> None:
        """Serve the voices an earlier process kept: owned, reusable and replayable as before the restart."""
        voices = self.voice_store.voices()
        for kept in voices:
            self._supervisor.restore(provider=kept.record.provider, task=kept.voice)
            await task_store.put(kept.record)
        if self.voice_store.path is None:
            log.info("voices_not_persistent", hint="set MANAGEMENT_CONFIG_PATH or VOICES_STATE_PATH")
        else:
            log.info("voices_restored", voices=len(voices), path=str(self.voice_store.path))

    async def aclose(self) -> None:
        await super().aclose()
        await self.voice_store.aclose()

    async def _create_task(self, provider: VoiceProvider, request: UnifiedVoiceRequest | UnifiedVoiceDesignRequest,
                           *, sync: bool) -> UnifiedVoiceTask:
        if isinstance(request, UnifiedVoiceDesignRequest):
            if not isinstance(provider, VoiceDesignProvider):
                raise GatewayError(f"Backend '{provider.name}' does not design voices.",
                                   code="unsupported_feature", status_code=400)
            return await provider.create_voice_design_task(request)
        if not isinstance(provider, VoiceCloneProvider):
            raise GatewayError(f"Backend '{provider.name}' does not clone voices.",
                               code="unsupported_feature", status_code=400)
        return await provider.create_voice_task(request)

    async def _get_task(self, provider: VoiceProvider, task_id: str) -> UnifiedVoiceTask:
        return await provider.get_voice_task(task_id)


class AudioService(_GenerationService[UnifiedAudioTask]):
    modality = "audio"
    provider_type = AudioProvider

    def __init__(self, registry: Registry, *, task_store: TaskStore, voice_service: VoiceService, **kwargs: Any):
        super().__init__(registry, **kwargs)
        self.task_store = task_store
        self.voice_service = voice_service

    async def prepare(self, request: UnifiedAudioRequest, key: KeyConfig | None) -> UnifiedAudioRequest:
        """Authorize and resolve a gateway voice before either create or estimate."""
        from mm_gateway.server.auth import authorize_task_access

        voice_id = request.parameters.voice
        if voice_id.startswith("voice_"):
            record = await self.task_store.get(voice_id)
            if record is None or record.modality != "voice":
                raise TaskNotFoundError("Voice not found.")
            if key is not None:
                authorize_task_access(self.registry, key, record)
            voice = await self.voice_service.get(record.provider_task_id or record.task_id,
                                                 backend_name=record.provider)
            if voice.status != "succeeded" or voice.verification_required or not voice.native_voice_id:
                raise GatewayError("The voice is not ready for speech generation.",
                                   code="voice_not_ready", status_code=409)
            return request.model_copy(update={"native_voice_id": voice.native_voice_id,
                                               "voice_backend": record.provider,
                                               "voice_account": voice.account_id,
                                               "voice_model": voice.voice_model})
        usable = self.registry.usable_for_modality(key, "audio")
        if not any(voice_id in prov.voice_presets() for name in usable
                   for _, prov in self.registry.accounts_of(name)):
            raise ValidationError("Unknown voice preset. Choose a voice from GET /v1/voices.")
        return request

    async def create(self, request: UnifiedAudioRequest, *, key: KeyConfig | None = None,
                     **kwargs: Any) -> UnifiedAudioTask:
        return await super().create(await self.prepare(request, key), key=key, **kwargs)

    async def _create_task(self, provider: AudioProvider, request: UnifiedAudioRequest, *,
                           sync: bool) -> UnifiedAudioTask:
        return await provider.create_audio_task(request)

    async def _get_task(self, provider: AudioProvider, task_id: str) -> UnifiedAudioTask:
        return await provider.get_audio_task(task_id)


class TranscriptionService(_GenerationService[UnifiedTranscriptionTask]):
    """Speech-to-text. Every adapter accepts a task at once and transcribes in the background (most providers answer
    synchronously; DashScope and Volcengine queue the work, which the adapter then polls)."""

    modality = "transcription"
    provider_type = TranscriptionProvider

    async def create(self, request: UnifiedTranscriptionRequest, **kwargs: Any) -> UnifiedTranscriptionTask:
        return await super().create(request, **kwargs)

    async def _create_task(self, provider: TranscriptionProvider, request: UnifiedTranscriptionRequest, *,
                           sync: bool) -> UnifiedTranscriptionTask:
        return await provider.create_transcription_task(request)

    async def _get_task(self, provider: TranscriptionProvider, task_id: str) -> UnifiedTranscriptionTask:
        task = await provider.get_transcription_task(task_id)
        # A transcription that finished with no transcript did not succeed, whatever its backend called it.
        if task.status == "succeeded" and not task.outputs:
            task.status = "failed"
            task.error = task.error or "the provider finished with no transcript"
        return task


__all__ = ["AudioService", "ImageService", "MusicService", "TranscriptionService", "VideoService", "VoiceService"]
