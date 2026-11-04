"""Synthetic create/poll task surface for synchronous image providers.

Most image backends (OpenAI, Imagen, Seedream, xAI, OpenRouter, Stable Image)
are synchronous: a single blocking call returns the finished images. The
gateway's image surface is task-based (create → poll) like video and music, so
this mixin wraps a provider's synchronous ``_generate_image`` as a synthetic
in-memory task: create mints a gateway-local id and records the request; the
first poll runs the blocking call and the task moves ``pending → running →
succeeded | failed``. Subsequent polls return the cached terminal task.

This mirrors the ElevenLabs music adapter and the Stability SVD video adapter.
The store is per-instance (one provider instance per backend in the registry),
so there is no cross-backend collision; it is process-local, like every other
in-memory task store in the gateway.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, ClassVar

from mm_gateway.observability.logging import get_logger
from mm_gateway.core.exceptions import (
    GatewayError,
    ProviderRequestError,
    TaskFailedError,
)
from mm_gateway.schemas.image import UnifiedImageRequest, UnifiedImageResponse, UnifiedImageTask


log = get_logger("provider.sync_image")


class SyncImageTaskMixin:
    """Mixin: implement ``create_image_task``/``get_image_task`` over a
    synchronous ``_generate_image``.

    Subclasses must call ``super().__init__(backend)`` (so this ``__init__``
    runs) and implement ``async def _generate_image(request) -> UnifiedImageResponse``.
    """

    # Providers whose ``_generate_image`` selects between a synchronous inline
    # upstream API and a native async task API from the ``sync`` intent
    # (DashScope) set this True so the mixin threads ``sync`` through. Providers
    # with a single path leave it False and keep the ``_generate_image(request)``
    # signature.
    _sync_aware_image: ClassVar[bool] = False

    def __init__(self, backend: Any) -> None:
        super().__init__(backend)  # type: ignore[misc]
        self._image_tasks: dict[str, dict[str, Any]] = {}

    async def _generate_one(self, request: UnifiedImageRequest, sync: bool | None) -> UnifiedImageResponse:
        if self._sync_aware_image:
            return await self._generate_image(request, sync=sync)  # type: ignore[attr-defined,call-arg]
        return await self._generate_image(request)  # type: ignore[attr-defined]

    async def _generate_images(self, request: UnifiedImageRequest, sync: bool | None) -> UnifiedImageResponse:
        """One generation, or for a backend with no output count as many as were asked for, merged (best_effort.py)."""
        count = request.fan_out
        if count <= 1:
            return await self._generate_one(request, sync)
        runs = [
            request.model_copy(update={"fan_out": 1, "seed": None if request.seed is None else request.seed + k})
            for k in range(count)
        ]
        results = await asyncio.gather(*(self._generate_one(run, sync) for run in runs), return_exceptions=True)
        done = [r for r in results if not isinstance(r, BaseException)]
        if not done:
            raise results[0]  # type: ignore[misc]
        if len(done) < count:
            log.warning("image_fan_out_partial", provider=self.name, asked=count, made=len(done),  # type: ignore[attr-defined]
                        error=str(next(r for r in results if isinstance(r, BaseException)))[:200])
        costs = [r.usage.cost for r in done if r.usage and r.usage.cost is not None]
        return done[0].model_copy(update={
            "data": [image for r in done for image in r.data],
            "usage": done[0].usage.model_copy(update={"cost": sum(costs)}) if costs and done[0].usage else done[0].usage,
        })

    async def create_image_task(
        self, request: UnifiedImageRequest, *, sync: bool | None = None,
    ) -> UnifiedImageTask:
        task_id = f"img-{uuid.uuid4().hex}"
        created_at = int(time.time())
        self._image_tasks[task_id] = {
            "model": request.model,
            "request": request,
            "sync": sync,
            "status": "pending",
            "created_at": created_at,
        }
        return UnifiedImageTask(
            task_id=task_id, provider=self.name, model=request.model,  # type: ignore[attr-defined]
            status="pending", created_at=created_at,
        )

    async def get_image_task(self, task_id: str) -> UnifiedImageTask:
        rec = self._image_tasks.get(task_id)
        if rec is None:
            raise ProviderRequestError(
                f"image task {task_id} not found", provider=self.name,  # type: ignore[attr-defined]
                status_code=404,
            )
        if rec["status"] in ("succeeded", "failed"):
            return UnifiedImageTask(
                task_id=task_id, provider=self.name, model=rec["model"],  # type: ignore[attr-defined]
                status=rec["status"], images=rec.get("images", []),
                error=rec.get("error"), usage=rec.get("usage"),
                created_at=rec["created_at"], completed_at=rec.get("completed_at"),
            )
        # Run the blocking generation now. ``sync`` carries the front-end's
        # resolved sync/async intent; providers that expose both a synchronous
        # inline API and a native async task API (DashScope) opt in via
        # ``_sync_aware_image`` and use it to pick the upstream path.
        rec["status"] = "running"
        request: UnifiedImageRequest = rec["request"]
        sync = rec.get("sync")
        try:
            resp = await self._generate_images(request, sync)
        except TaskFailedError as exc:
            rec["status"] = "failed"; rec["error"] = exc.message
            raise
        except GatewayError as exc:
            rec["status"] = "failed"; rec["error"] = exc.message
            raise
        except Exception as exc:  # noqa: BLE001
            rec["status"] = "failed"; rec["error"] = str(exc)
            raise ProviderRequestError(
                f"{self.name} image failed: {exc}",  # type: ignore[attr-defined]
                provider=self.name,  # type: ignore[attr-defined]
            ) from exc
        # An entry with neither a URL nor bytes is no image: it must not pass for one
        images = [d for d in (resp.data or []) if d.url or d.b64_json]
        if not images:
            rec["status"] = "failed"; rec["error"] = "provider returned no images"
            raise TaskFailedError(
                f"{self.name} image returned no images",  # type: ignore[attr-defined]
                provider=self.name,  # type: ignore[attr-defined]
            )
        rec["status"] = "succeeded"
        rec["completed_at"] = int(time.time())
        rec["images"] = images
        rec["usage"] = resp.usage
        return UnifiedImageTask(
            task_id=task_id, provider=self.name, model=rec["model"],  # type: ignore[attr-defined]
            status="succeeded", images=images, usage=resp.usage,
            created_at=rec["created_at"], completed_at=rec["completed_at"],
        )
