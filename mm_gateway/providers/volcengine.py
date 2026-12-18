"""Volcengine Ark provider — Seedream (image) and Seedance (video).

Both modalities are served by the same ``AsyncArk`` client:

* **Image** (Seedream) via ``client.images.generate`` — OpenAI-compatible.
* **Video** (Seedance 2.x; 1.0 is offline) via ``client.content_generation.tasks`` — the
  typed wrapper around ``POST/GET /contents/generations/tasks``. A single model
  id (e.g. ``doubao-seedance-2-0-260128``) serves text-to-video,
  image-to-video and reference-to-video; the *content parts* decide the mode
  (a ``text`` part for the prompt, ``image_url`` parts with roles like
  ``first_frame`` / ``last_frame`` / ``reference_image``, and ``video_url`` /
  ``audio_url`` parts for Seedance 2.x multi-modal references).
"""

from __future__ import annotations

import math
import time
from typing import Any, ClassVar

import httpx
from volcenginesdkarkruntime import AsyncArk
from volcenginesdkarkruntime._base_client import make_request_options
from volcenginesdkarkruntime.types.images import ImagesResponse

from mm_gateway.core.base import ImageProvider, VideoProvider
from mm_gateway.core.exceptions import ProviderNotConfiguredError, ProviderRequestError, TaskFailedError
from mm_gateway.observability.httplog import backend_event_hooks
from mm_gateway.observability.logging import get_logger
from mm_gateway.providers._dimensions import aspect_ratio, pixel_size
from mm_gateway.providers._http import proxy_kwargs
from mm_gateway.providers._sync_image import SyncImageTaskMixin
from mm_gateway.providers._transcription_volcengine import VolcengineTranscriptionMixin
from mm_gateway.providers._video_content import frames_over_references, has_frame
from mm_gateway.schemas.image import (
    ImageData,
    ImageUsage,
    UnifiedImageRequest,
    UnifiedImageResponse,
)
from mm_gateway.schemas.video import UnifiedVideoRequest, UnifiedVideoTask, VideoUsage

log = get_logger("provider.volcengine")


def _logged_httpx(proxy_url: str | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(event_hooks=backend_event_hooks(), **proxy_kwargs(proxy_url))

_BASE = "https://ark.cn-beijing.volces.com/api/v3"

# Ark task statuses -> unified lifecycle.
# ("queued" is the Ark pre-run state; "running" once generation starts.)
_STATUS_MAP = {
    "queued": "pending",
    "running": "running",
    "succeeded": "succeeded",
    "failed": "failed",
    "cancelled": "cancelled",
}

# Seedance resolution tiers by frame area: a tier's frames have about the same pixel count at every ratio (854x480
# and 640x640 at 480p, 1280x720 and 960x960 at 720p, 1920x1080 and 1440x1440 at 1080p, 3840x2160 and 2880x2880 at
# 4k in the video API's pixel tables), so dimensions pick the tier nearest their area. A short side would not:
# 960x960 is 720p, and 2160 has no "2160p" on Ark.
_SEEDANCE_TIERS = (("480p", 854 * 480), ("720p", 1280 * 720), ("1080p", 1920 * 1080), ("4k", 3840 * 2160))


def _seedance_resolution(request: UnifiedVideoRequest) -> str | None:
    """Ark's ``resolution`` (480p, 720p, 1080p or 4k) for the request's resolution or dimensions."""
    if request.resolution:
        value = request.resolution.strip().lower()
        return "4k" if value == "2160p" else value
    if not request.width or not request.height:
        return None
    area = request.width * request.height
    return min(_SEEDANCE_TIERS, key=lambda tier: abs(math.log(area / tier[1])))[0]


# SDK request options a request's ``extra`` may carry: not fields of the image body
_REQUEST_OPTIONS = ("extra_headers", "extra_query", "timeout")


class VolcengineProvider(VolcengineTranscriptionMixin, SyncImageTaskMixin, ImageProvider, VideoProvider):
    name = "volcengine"
    image_models: ClassVar[list[str]] = [
        "doubao-seedream-5-5-261028",
        "doubao-seedream-5-0-pro-260628",
        "doubao-seedream-5-0-flash-260915",
        "doubao-seedream-4-0-260415",
        # Offline since 2026-11-24 and 2026-05-11.
        "doubao-seedream-4-0-250828",
        "doubao-seedream-3-0-t2i-250415",
    ]
    video_models: ClassVar[list[str]] = [
        # Seedance 2.x — one omni model per tier; the content parts pick t2v / i2v / r2v.
        "doubao-seedance-2-5-260628",
        "doubao-seedance-2-5-flash-261115",
        "doubao-seedance-2-0-260128",
        "doubao-seedance-2-0-fast-260128",
        "doubao-seedance-2-0-mini-260615",
        # Seedance 1.0 — distinct t2v / i2v model ids; offline since 2026-11-24 and 2026-05-11.
        "doubao-seedance-1-0-pro-250528",
        "doubao-seedance-1-0-lite-i2v-250428",
    ]

    def __init__(self, backend):
        super().__init__(backend)
        if not backend.api_key:
            raise ProviderNotConfiguredError("volcengine")
        # Ark's Seed models transcribe with the Ark key; Doubao Speech's models need its own key (extra).
        self.transcription_models = self._volcengine_transcription_models()
        # Per-modality clients honor the sync/async URL split resolved by
        # ``config.py``: image (Seedream) uses ``base_url`` (the
        # ``*_IMAGE_BASE_URL`` sync endpoint, preferred); video (Seedance) uses
        # ``extra["video_base_url"]`` (the ``*_VIDEO_BASE_URL`` async endpoint)
        # when it differs from the image one. For the real Ark API both share
        # one host, so the two clients collapse to the same base unless an
        # operator pins them apart.
        image_base = backend.base_url or _BASE
        video_base = backend.extra.get("video_base_url") or image_base
        proxy_url = backend.extra.get("outbound_proxy")
        self._ark = AsyncArk(api_key=backend.api_key, base_url=image_base,
                             http_client=_logged_httpx(proxy_url))
        self._ark_video = AsyncArk(api_key=backend.api_key, base_url=video_base,
                                   http_client=_logged_httpx(proxy_url))

    async def _generate_image(self, request: UnifiedImageRequest) -> UnifiedImageResponse:
        body: dict[str, Any] = {"model": request.model, "prompt": request.prompt() or ""}
        if size := pixel_size(request):
            body["size"] = size
        if request.response_format:
            body["response_format"] = request.response_format
        # No Seedream since 3.0 (offline) takes seed or guidance_scale: best_effort reports them dropped.
        if request.watermark is not None:
            body["watermark"] = request.watermark
        if request.output_format:
            body["output_format"] = request.output_format
        if request.input_images():
            body["image"] = [i.uri() for i in request.input_images()]
        extra = dict(request.extra)
        options = {name: extra.pop(name) for name in _REQUEST_OPTIONS if name in extra}
        # Fields the SDK has no argument for (background, layer_decomposition_options) travel in extra_body
        extra_body = extra.pop("extra_body", None) or {}
        body.update(extra)
        body.update(extra_body)
        body.pop("stream", None)  # one image, answered whole
        # The SDK's images.generate sends every argument it has, the unset ones as null (seed, guidance_scale,
        # tools, sequential_image_generation, …), fields Seedream 5.x does not document; only what is set is sent.
        body = {k: v for k, v in body.items() if v is not None}

        try:
            resp = await self._ark.post("/images/generations", body=body, cast_to=ImagesResponse,
                                        options=make_request_options(**options))
        except Exception as exc:
            raise ProviderRequestError(f"volcengine image failed: {exc}", provider="volcengine") from exc

        data = [ImageData(url=getattr(d, "url", None), b64_json=getattr(d, "b64_json", None))
                for d in (resp.data or [])]
        if not any(d.url or d.b64_json for d in data):
            # A refused or failed image answers 200 with its reason beside the entries
            errors = [getattr(d, "error", None) for d in (resp.data or [])] + [getattr(resp, "error", None)]
            reason = next((getattr(e, "message", None) or str(e) for e in errors if e), "no images returned")
            raise TaskFailedError(f"volcengine image failed: {reason}", provider="volcengine")
        usage = None
        if getattr(resp, "usage", None):
            usage = ImageUsage(total_tokens=getattr(resp.usage, "total_tokens", None))
        return UnifiedImageResponse(
            created=getattr(resp, "created_at", None) or int(time.time()),
            data=data, model=request.model, provider=self.name, usage=usage,
        )

    # -- Seedance video --------------------------------------------------- #

    async def create_video_task(self, request: UnifiedVideoRequest) -> UnifiedVideoTask:
        # The unified request *is* the Seedance content-array shape, so the
        # content parts pass straight through (as dicts the Ark SDK accepts).
        # On Seedance 2.x, first frame, first+last frame and multimodal
        # references are exclusive modes: a request with a frame keeps it and
        # drops the references.
        seedance2 = "seedance-2" in request.model
        parts = list(request.content)
        if seedance2:
            parts, dropped = frames_over_references(request)
            if dropped:
                log.info("volcengine_seedance_references_dropped_for_frames",
                         model=request.model, dropped=dropped)
        content = [p.model_dump(exclude_none=True) for p in parts]
        kwargs: dict[str, Any] = {"model": request.model, "content": content}
        if request.duration is not None:
            kwargs["duration"] = int(request.duration)
        if resolution := _seedance_resolution(request):
            kwargs["resolution"] = resolution
        ratio = aspect_ratio(request)
        if ratio and ratio != "adaptive" and "seedance-2-5" in request.model and has_frame(parts):
            # Seedance 2.5 keeps the first frame's ratio and fails a task that names another one
            log.info("volcengine_seedance_ratio_left_to_first_frame", model=request.model, ratio=ratio)
            ratio = None
        if ratio:
            kwargs["ratio"] = ratio
        if request.watermark is not None:
            kwargs["watermark"] = request.watermark
        if request.generate_audio is not None:
            kwargs["generate_audio"] = request.generate_audio
        if request.callback_url:
            kwargs["callback_url"] = request.callback_url
        if request.return_last_frame is not None:
            kwargs["return_last_frame"] = request.return_last_frame
        # Seedance 1.0 knobs. Seedance 2.x has none of them: best_effort says a fixed camera in the prompt, turns
        # frames into seconds and reports a seed dropped.
        if not seedance2:
            if request.camera_fixed is not None:
                kwargs["camera_fixed"] = request.camera_fixed
            if request.seed is not None:
                kwargs["seed"] = request.seed
            frames = request.frame_count
            if frames is None:
                frames = request.extra.get("frames")
            if frames is not None:
                kwargs["frames"] = frames
        if (v := request.extra.get("draft")) is not None:
            kwargs["draft"] = v
        if (v := request.extra.get("service_tier")) is not None:
            kwargs["service_tier"] = v
        if (v := request.extra.get("priority")) is not None:
            kwargs["priority"] = v

        try:
            result = await self._ark_video.content_generation.tasks.create(**kwargs)
        except Exception as exc:
            raise ProviderRequestError(f"volcengine video create failed: {exc}", provider="volcengine") from exc

        task_id = getattr(result, "id", None) or ""
        if not task_id:
            raise ProviderRequestError("volcengine video create returned no task id", provider="volcengine")
        return UnifiedVideoTask(task_id=task_id, provider=self.name, model=request.model, status="pending")

    async def get_video_task(self, task_id: str) -> UnifiedVideoTask:
        try:
            result = await self._ark_video.content_generation.tasks.get(task_id=task_id)
        except Exception as exc:
            raise ProviderRequestError(f"volcengine video poll failed: {exc}", provider="volcengine") from exc

        status = _STATUS_MAP.get(getattr(result, "status", "") or "", "running")
        task = UnifiedVideoTask(
            task_id=task_id, provider=self.name,
            model=getattr(result, "model", "") or "",
            status=status,  # type: ignore[arg-type]
            created_at=_to_epoch(getattr(result, "created_at", None)),
            completed_at=_to_epoch(getattr(result, "updated_at", None)),
        )
        content = getattr(result, "content", None)
        if content is not None:
            video_url = getattr(content, "video_url", None)
            if video_url:
                task.video_urls = [video_url]
            last_frame = getattr(content, "last_frame_url", None)
            if last_frame:
                task.cover_url = last_frame
        usage = getattr(result, "usage", None)
        if usage is not None:
            task.usage = VideoUsage(extra={
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            })
        err = getattr(result, "error", None)
        if err is not None and status == "failed":
            code = getattr(err, "code", "") or ""
            message = getattr(err, "message", "") or ""
            task.error = f"{code}: {message}".strip(": ")
        return task


def _to_epoch(value: Any) -> int | None:
    """Ark timestamps are Unix-epoch seconds (int); pass through unchanged."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    # Tolerate a numeric/float or ISO string defensively.
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
