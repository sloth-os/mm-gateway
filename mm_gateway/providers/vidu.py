"""Vidu provider — video (Vidu Q4 preview, Q3, Q2, Q1, 2.0) and image (Q2, Q1) over ``https://api.vidu.com``.

Every Vidu generation is a two-phase async task: ``POST /ent/v2/<surface>`` answers ``{task_id, state, credits}``
and ``GET /ent/v2/tasks/{id}/creations`` answers ``{state, err_code, credits, creations: [{url, cover_url,
watermarked_url}]}``; the URLs last 24 hours. Auth is ``Authorization: Token <key>``. Mainland-China accounts use
``https://api.vidu.cn`` (the backend's ``base_url``).

Video has one surface per mode, picked from the content parts:

* ``text2video``: the prompt alone;
* ``img2video``: a ``first_frame``;
* ``start-end2video``: a ``first_frame`` and a ``last_frame``;
* ``reference2video``: ``reference_image`` parts (``images``), with ``reference_video`` (``videos``, viduq2-pro) and
  ``reference_audio`` (``sounds``: voices for viduq4-preview and viduq3-mix, -ad and -drama).

A model serves only some surfaces, and each surface documents its own durations, resolutions, ratios and switches
(``VIDEO_MODELS``). A field is sent only where Vidu documents it for that model and surface, and a duration,
resolution or ratio the surface does not take moves to the nearest one it does. Frames and references are exclusive
modes: a request with a frame keeps it and drops the references. A watermark lands only on ``watermarked_url``, so a
task created with one has its id prefixed ``wm:`` and its poll returns that URL.

Images (``POST /ent/v2/reference2image``: text-to-image, editing and reference-to-image from up to 7 images) are
polled to completion inside one call that ``SyncImageTaskMixin`` wraps as a synthetic task, so best effort's
output-count fan-out applies.

Docs: https://platform.vidu.com/docs/overview/model-map and the API reference under
https://platform.vidu.com/docs/api-reference/ (every page has a ``.md`` twin); the catalogue entries in
``mm_gateway/models/limits.py`` cite the pages for each model.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar

import httpx

from mm_gateway.core.base import ImageProvider, VideoProvider
from mm_gateway.core.exceptions import (
    ProviderNotConfiguredError,
    ProviderRequestError,
    ProviderTimeoutError,
    TaskFailedError,
    UnsupportedFeatureError,
    ValidationError,
)
from mm_gateway.observability.logging import get_logger
from mm_gateway.providers._dimensions import aspect_ratio
from mm_gateway.providers._http import _map_status, make_client
from mm_gateway.providers._sync_image import SyncImageTaskMixin
from mm_gateway.schemas.image import ImageData, ImageUsage, UnifiedImageRequest, UnifiedImageResponse
from mm_gateway.schemas.video import UnifiedVideoRequest, UnifiedVideoTask, VideoUsage

log = get_logger("provider.vidu")

_BASE = "https://api.vidu.com"
# A create carries base64 media of up to 20 MB, so allow a slow upload.
_TIMEOUT = 180.0

# Video surfaces: the path under /ent/v2 for each mode.
TEXT = "text2video"
IMAGE = "img2video"
START_END = "start-end2video"
REFERENCE = "reference2video"
_LABELS = {
    TEXT: "text-to-video",
    IMAGE: "image-to-video",
    START_END: "first-last-frame video",
    REFERENCE: "reference-to-video",
}

# Task ``state`` -> unified lifecycle. A task the user cancelled fails with err_code UserCancelled.
_STATE_MAP = {
    "created": "pending",
    "queueing": "pending",
    "processing": "running",
    "success": "succeeded",
    "failed": "failed",
}

# Error ``reason``s that mean "slow down": a 429, so auto mode cools the account down instead of blaming the request.
_RATE_LIMITED = frozenset({"TooManyRequests", "QuotaExceeded", "SystemThrottling"})

# err_code -> what it means, from the error-code table.
_ERRORS = {
    "BadRequest": "invalid request",
    "FieldLacking": "a field is missing or empty",
    "FieldUnwanted": "a field should not be provided",
    "FieldItemCountOutOfRange": "a field has too many or too few items",
    "FieldInvalid": "a field failed validation",
    "PageSizeOutOfRange": "invalid image size (under 50 MB, jpg/jpeg/png/webp, aspect ratio within 1:4-4:1)",
    "ImageDownloadFailure": "an input image could not be downloaded",
    "ImageFormatInvalid": "an input image has an unsupported format",
    "ImageSizeInvalid": "an input image is too large or too small",
    "ImageCheckBodyJointsFailed": "body detection failed on an input image",
    "ImageCheckFaceFailed": "face detection failed on an input image",
    "ImageObjectsUndetected": "the body or face in an input image is too occluded",
    "VideoDownloadFailure": "an input video could not be downloaded",
    "VideoFormatInvalid": "an input video has an unsupported format",
    "TaskPromptPolicyViolation": "the prompt was blocked by content moderation",
    "AuditSubmitIllegal": "the input did not pass the security review",
    "CreationPolicyViolation": "the generated content was blocked by content moderation",
    "PhotoAuditNotPass": "an input image did not pass review",
    "AuditFailed": "review failed",
    "FaceDetectFailure": "face detection failed",
    "FaceDetectNotPass": "face detection did not pass",
    "NoFaceDetected": "no face detected",
    "MultiFaceDetected": "more than one face detected",
    "CreditInsufficient": "the Vidu account has insufficient credits",
    "ModelUnavailable": "the model is unavailable",
    "UserCancelled": "the task was cancelled",
    "Unauthorized": "not authenticated",
    "Forbidden": "the request lacks permission",
    "TaskNotFound": "task not found",
    "QuotaExceeded": "concurrency limit exceeded",
    "TooManyRequests": "too many requests",
    "SystemThrottling": "the system is throttling",
    "InternalServiceFailure": "internal service failure",
    "OperationInProcess": "the request is being processed",
    "Unknown": "unknown cause",
}

# A watermarked task's id carries this prefix so its poll returns the watermarked copy.
_WATERMARKED = "wm:"


def _span(low: int, high: int) -> tuple[int, ...]:
    return tuple(range(low, high + 1))


@dataclass(frozen=True)
class Surface:
    """What one model takes on one video surface, as Vidu documents it."""

    seconds: tuple[int, ...]
    # Resolution tokens, lowest first.
    resolutions: tuple[str, ...]
    # ``aspect_ratio`` values (text and reference surfaces; frames keep their own shape). ``auto`` follows the input.
    ratios: tuple[str, ...] = ()
    # The body documents the ``audio`` switch (sound with the picture).
    audio: bool = False
    # Reference surfaces: ``videos`` (reference videos) and ``sounds`` (reference voices).
    videos: bool = False
    sounds: bool = False
    # ``watermark`` (the watermarked copy is ``watermarked_url``) and ``movement_amplitude``.
    watermark: bool = False
    movement: bool = False


_Q_RES = ("540p", "720p", "1080p")
_Q4_RES = ("540p", "720p", "1080p", "2K", "4K")
_FAST_RES = ("720p", "1080p")
_RATIOS = ("16:9", "9:16", "1:1", "3:4", "4:3")
_RATIOS_AUTO = (*_RATIOS, "auto")

# Model -> surface -> what it takes. Ordered as the model map lists them (the auto-router's stable tie-break).
VIDEO_MODELS: dict[str, dict[str, Surface]] = {
    "viduq4-preview": {
        IMAGE: Surface(_span(3, 16), _Q4_RES, audio=True),
        REFERENCE: Surface(_span(3, 16), _Q4_RES, _RATIOS, audio=True, sounds=True),
    },
    "viduq3-pro": {
        TEXT: Surface(_span(1, 16), _Q_RES, _RATIOS, audio=True),
        IMAGE: Surface(_span(1, 16), _Q_RES, audio=True),
        START_END: Surface(_span(1, 16), _Q_RES, audio=True),
    },
    "viduq3-pro-fast": {
        IMAGE: Surface(_span(1, 16), _FAST_RES, audio=True),
        START_END: Surface(_span(1, 16), _FAST_RES, audio=True),
    },
    "viduq3-turbo": {
        TEXT: Surface(_span(1, 16), _Q_RES, _RATIOS, audio=True),
        IMAGE: Surface(_span(1, 16), _Q_RES, audio=True),
        START_END: Surface(_span(1, 16), _Q_RES, audio=True),
        REFERENCE: Surface(_span(3, 16), _Q_RES, _RATIOS_AUTO, audio=True),
    },
    "viduq3": {
        REFERENCE: Surface(_span(3, 16), _Q_RES, _RATIOS_AUTO, audio=True),
    },
    # Mix and Ad document no audio switch; Drama takes 16:9 or 9:16 only.
    "viduq3-mix": {
        REFERENCE: Surface(_span(3, 15), _FAST_RES, _RATIOS_AUTO, sounds=True),
    },
    "viduq3-ad": {
        REFERENCE: Surface(_span(3, 15), _FAST_RES, _RATIOS_AUTO, sounds=True),
    },
    "viduq3-drama": {
        REFERENCE: Surface(_span(3, 15), _FAST_RES, ("16:9", "9:16", "auto"), audio=True, sounds=True),
    },
    # Q2: the audio switch is documented for image-to-video and text-to-video only; start-end adds 360p.
    "viduq2-pro": {
        IMAGE: Surface(_span(1, 10), _Q_RES, audio=True),
        START_END: Surface(_span(1, 10), ("360p", *_Q_RES)),
        REFERENCE: Surface(_span(1, 10), _Q_RES, _RATIOS_AUTO, videos=True),
    },
    "viduq2-pro-fast": {
        IMAGE: Surface(_span(1, 10), _FAST_RES),
        START_END: Surface(_span(1, 10), _FAST_RES),
    },
    "viduq2-turbo": {
        IMAGE: Surface(_span(1, 10), _Q_RES, audio=True),
        START_END: Surface(_span(1, 10), ("360p", *_Q_RES)),
    },
    "viduq2": {
        TEXT: Surface(_span(1, 10), _Q_RES, _RATIOS, audio=True),
        REFERENCE: Surface(_span(1, 10), _Q_RES, _RATIOS_AUTO),
    },
    # Q1: 5 s at 1080p; watermark everywhere, movement amplitude on every surface but text-to-video.
    "viduq1": {
        TEXT: Surface((5,), ("1080p",), _RATIOS, audio=True, watermark=True),
        IMAGE: Surface((5,), ("1080p",), audio=True, watermark=True, movement=True),
        START_END: Surface((5,), ("1080p",), watermark=True, movement=True),
        REFERENCE: Surface((5,), ("1080p",), _RATIOS_AUTO, watermark=True, movement=True),
    },
    "viduq1-classic": {
        IMAGE: Surface((5,), ("1080p",), audio=True, watermark=True, movement=True),
        START_END: Surface((5,), ("1080p",), watermark=True, movement=True),
    },
    # Vidu 2.0: 4 or 8 s (8 s at 720p only); reference-to-video 4 s at 360p or 720p.
    "vidu2.0": {
        IMAGE: Surface((4, 8), ("360p", "720p", "1080p"), movement=True),
        START_END: Surface((4, 8), ("360p", "720p", "1080p"), movement=True),
        REFERENCE: Surface((4,), ("360p", "720p"), _RATIOS_AUTO, movement=True),
    },
}


@dataclass(frozen=True)
class ImageModel:
    """What a model takes on ``reference2image``."""

    min_images: int
    max_images: int
    ratios: tuple[str, ...]
    resolutions: tuple[str, ...]


IMAGE_MODELS: dict[str, ImageModel] = {
    # Text-to-image, editing and reference-to-image; auto keeps the first input image's ratio.
    "viduq2": ImageModel(0, 7, ("16:9", "9:16", "1:1", "3:4", "4:3", "21:9", "2:3", "3:2", "auto"),
                         ("1080p", "2K", "4K")),
    # Reference-to-image only.
    "viduq1": ImageModel(1, 7, _RATIOS, ("1080p",)),
}


def best_effort_family(model: str) -> str:
    """The ``best_effort.BEST_EFFORT_NATIVE["video"]`` row of what ``model``'s surfaces carry."""
    surfaces = VIDEO_MODELS.get(model)
    if surfaces is None:
        return "vidu"
    if any(s.watermark for s in surfaces.values()):
        return "vidu-q1"
    if any(s.movement for s in surfaces.values()):
        return "vidu2.0"
    if any(s.audio for s in surfaces.values()):
        return "vidu"
    return "vidu-no-audio-switch"


# --------------------------------------------------------------------------- #
# Values: the nearest one a surface takes
# --------------------------------------------------------------------------- #

# A resolution tier's frame area at 16:9: tiers are matched by area, so 960x960 is 720p like 1280x720.
_TIER_SHORT_SIDE = {"360p": 360, "540p": 540, "720p": 720, "1080p": 1080, "2K": 1440, "4K": 2160}
_K_SHORT_SIDE = {1: 1080, 2: 1440, 4: 2160, 8: 4320}


def _area(short_side: int) -> float:
    return short_side * short_side * 16 / 9


def _token_area(token: str) -> float | None:
    """The nominal 16:9 frame area a resolution token names (``720p``, ``1080P``, ``2k``, ``2160p``), or None."""
    value = token.strip().lower()
    if value.endswith("p") and value[:-1].isdigit():
        return _area(int(value[:-1]))
    if value.endswith("k") and value[:-1].isdigit() and int(value[:-1]) in _K_SHORT_SIDE:
        return _area(_K_SHORT_SIDE[int(value[:-1])])
    return None


def _resolution(request: Any, offered: tuple[str, ...] | None) -> str | None:
    """Vidu's resolution token for the request's resolution or dimensions: the nearest the surface offers."""
    area: float | None = None
    if request.resolution:
        area = _token_area(request.resolution)
        if area is None:
            # Not a tier name: pass it through and let Vidu judge it.
            return request.resolution
    elif request.width and request.height:
        area = float(request.width * request.height)
    if area is None:
        return None
    tiers = offered or tuple(_TIER_SHORT_SIDE)
    # Nearest by area; on a tie the larger tier, so the output is never smaller than asked.
    return min(tiers, key=lambda t: (abs(math.log(area / _area(_TIER_SHORT_SIDE[t]))), -_TIER_SHORT_SIDE[t]))


def _ratio_value(ratio: str) -> float | None:
    left, sep, right = ratio.partition(":")
    try:
        value = float(left) / float(right) if sep else None
    except (ValueError, ZeroDivisionError):
        return None
    return value if value and value > 0 else None


def _nearest_ratio(wanted: str, offered: tuple[str, ...]) -> str | None:
    """``wanted``, or the offered ratio nearest it; ``auto``/``adaptive`` become ``auto`` where offered."""
    if wanted in offered:
        return wanted
    if wanted.strip().lower() in ("auto", "adaptive"):
        return "auto" if "auto" in offered else None
    value = _ratio_value(wanted)
    numeric = {r: v for r in offered if (v := _ratio_value(r)) is not None}
    if value is None or not numeric:
        return None
    return min(numeric, key=lambda r: abs(math.log(numeric[r] / value)))


def _nearest_seconds(seconds: float, offered: tuple[int, ...]) -> int:
    # On a tie the longer, so the video is never shorter than asked.
    return min(offered, key=lambda s: (abs(s - seconds), -s))


def _movement(intensity: int) -> str:
    """``motion_intensity`` (0-255) as Vidu's ``movement_amplitude``, on best effort's subtle/moderate/strong scale."""
    return "small" if intensity < 85 else "medium" if intensity < 170 else "large"


# --------------------------------------------------------------------------- #
# Request bodies
# --------------------------------------------------------------------------- #


def _pick_surface(request: UnifiedVideoRequest) -> tuple[str, dict[str, list[str]]]:
    """The surface the content parts ask for, and the media it carries."""
    first, last = request.first_image(), request.last_image()
    references = request.reference_images()
    videos = request.reference_videos()
    sounds = request.reference_audios()
    if first or last:
        if references or videos or sounds:
            log.info("vidu_references_dropped_for_frames", model=request.model,
                     dropped=len(references) + len(videos) + len(sounds))
        if not first:
            raise UnsupportedFeatureError(
                "Vidu makes a first-last-frame video from both frames: send a first_frame with the last_frame.",
                provider="vidu",
            )
        return (START_END, {"images": [first, last]}) if last else (IMAGE, {"images": [first]})
    if references or videos or sounds:
        media: dict[str, list[str]] = {"images": references}
        if videos:
            media["videos"] = videos
        if sounds:
            media["sounds"] = sounds
        return REFERENCE, media
    return TEXT, {}


def video_body(request: UnifiedVideoRequest) -> tuple[str, dict[str, Any]]:
    """The surface for ``request`` and the body Vidu documents for its model there."""
    model = request.model
    name, media = _pick_surface(request)
    surfaces = VIDEO_MODELS.get(model)
    surface: Surface | None = None
    if surfaces is not None:
        surface = surfaces.get(name)
        if surface is None:
            raise UnsupportedFeatureError(
                f"Vidu model '{model}' has no {_LABELS[name]}; it makes "
                + ", ".join(_LABELS[s] for s in surfaces) + ".",
                provider="vidu",
            )
    if name == REFERENCE:
        # Reference videos and voices only where the model documents them; the images stay
        for kind in ("videos", "sounds"):
            if kind in media and surface is not None and not getattr(surface, kind):
                log.warning(f"vidu_reference_{kind}_dropped", model=model, dropped=len(media.pop(kind)))
        if not media["images"]:
            raise UnsupportedFeatureError(
                "Vidu reference-to-video needs at least one reference image.", provider="vidu",
            )
    prompt = request.prompt()
    if name in (TEXT, REFERENCE) and not prompt:
        raise ValidationError(f"Vidu {_LABELS[name]} needs a text prompt.", provider="vidu")

    body: dict[str, Any] = {"model": model, **media}
    if prompt:
        body["prompt"] = prompt
        if name == IMAGE:
            # Use the prompt as written: a recommended prompt (viduq4-preview's default) would replace it
            body["is_rec"] = False
    if request.duration is not None and request.duration > 0:
        offered = surface.seconds if surface is not None else None
        seconds = _nearest_seconds(request.duration, offered) if offered else max(1, round(request.duration))
        if offered and seconds != request.duration:
            log.info("vidu_duration_moved", model=model, surface=name, asked=request.duration, sent=seconds)
        body["duration"] = seconds
    resolution = _resolution(request, surface.resolutions if surface is not None else None)
    if model == "vidu2.0" and body.get("duration") == 8 and resolution != "720p":
        # Vidu 2.0 makes 8 s videos at 720p only
        log.info("vidu_resolution_moved", model=model, asked=resolution, sent="720p", reason="8 s is 720p only")
        resolution = "720p"
    if resolution:
        body["resolution"] = resolution
    wanted = aspect_ratio(request)
    if wanted and name in (TEXT, REFERENCE):
        ratio = _nearest_ratio(wanted, surface.ratios) if surface is not None else wanted
        if ratio:
            body["aspect_ratio"] = ratio
        else:
            log.info("vidu_ratio_dropped", model=model, surface=name, ratio=wanted)
    elif wanted:
        log.info("vidu_ratio_left_to_frames", model=model, surface=name, ratio=wanted)
    if request.generate_audio is not None:
        if surface is None or surface.audio:
            body["audio"] = request.generate_audio
        else:
            log.info("vidu_audio_switch_dropped", model=model, surface=name, audio=request.generate_audio)
    if request.seed is not None:
        body["seed"] = request.seed
    if request.watermark is not None and (surface is None or surface.watermark):
        body["watermark"] = request.watermark
    if request.motion_intensity is not None and surface is not None and surface.movement:
        body["movement_amplitude"] = _movement(request.motion_intensity)
    if request.callback_url:
        body["callback_url"] = request.callback_url
    # Vidu knobs an operator or a compatibility translator stashed (off_peak, payload, voice_id, bgm, wm_position, ...)
    body.update(request.extra)
    return name, body


def image_body(request: UnifiedImageRequest) -> dict[str, Any]:
    """The ``reference2image`` body for ``request``."""
    spec = IMAGE_MODELS.get(request.model)
    prompt = request.prompt()
    if not prompt:
        raise ValidationError("Vidu image generation needs a text prompt.", provider="vidu")
    images = [part.uri() for part in request.input_images()]
    if spec is not None and len(images) < spec.min_images:
        raise UnsupportedFeatureError(
            f"Vidu model '{request.model}' makes images from references only: send 1 to {spec.max_images} images.",
            provider="vidu",
        )
    body: dict[str, Any] = {"model": request.model, "prompt": prompt}
    if images:
        body["images"] = images
    if request.seed is not None:
        body["seed"] = request.seed
    wanted = aspect_ratio(request)
    if wanted:
        ratio = _nearest_ratio(wanted, spec.ratios) if spec is not None else wanted
        if ratio:
            body["aspect_ratio"] = ratio
    elif images and spec is not None and "auto" in spec.ratios:
        # An edit keeps its source's shape: auto follows the first image, where the default would be 16:9
        body["aspect_ratio"] = "auto"
    if resolution := _resolution(request, spec.resolutions if spec is not None else None):
        body["resolution"] = resolution
    if request.callback_url:
        body["callback_url"] = request.callback_url
    body.update(request.extra)
    return body


# --------------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------------- #


def _error_text(code: str | None) -> str | None:
    if not code:
        return None
    meaning = _ERRORS.get(code)
    return f"{code}: {meaning}" if meaning else code


def _creations(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in data.get("creations") or [] if isinstance(c, dict)]


def _epoch(value: Any) -> int | None:
    """Vidu's ISO-8601 ``created_at`` (``2025-01-01T15:41:31.968916Z``) as epoch seconds."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def _split_task_id(task_id: str) -> tuple[str, bool]:
    """``(Vidu task id, watermark asked)`` for a gateway-held task id."""
    if task_id.startswith(_WATERMARKED):
        return task_id[len(_WATERMARKED):], True
    return task_id, False


class ViduProvider(SyncImageTaskMixin, ImageProvider, VideoProvider):
    name = "vidu"
    image_models: ClassVar[list[str]] = list(IMAGE_MODELS)
    video_models: ClassVar[list[str]] = list(VIDEO_MODELS)

    # Image tasks are polled inside the synthetic task's first poll (about 5 minutes at most).
    _image_poll_interval: ClassVar[float] = 2.0
    _image_poll_attempts: ClassVar[int] = 150

    def __init__(self, backend):
        super().__init__(backend)
        if not backend.api_key:
            raise ProviderNotConfiguredError("vidu")
        # Image and video honor the *_IMAGE_BASE_URL / *_VIDEO_BASE_URL split resolved by config.py; one host serves
        # both, so the two clients collapse unless an operator pins them apart.
        image_base = backend.base_url or _BASE
        video_base = backend.extra.get("video_base_url") or image_base
        headers = {"Authorization": f"Token {backend.api_key}", "Content-Type": "application/json"}
        proxy_url = backend.extra.get("outbound_proxy")
        self._client = make_client(image_base, timeout=_TIMEOUT, headers=headers, proxy_url=proxy_url)
        self._client_video = make_client(video_base, timeout=_TIMEOUT, headers=headers, proxy_url=proxy_url)

    async def _call(self, client: httpx.AsyncClient, method: str, path: str,
                    body: dict[str, Any] | None = None) -> dict[str, Any]:
        """One Vidu call: its JSON object, or the gateway error for a transport failure or a rejection."""
        try:
            resp = await client.request(method, path, json=body)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"vidu request timed out: {exc}", provider=self.name) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"vidu transport error: {exc}", provider=self.name) from exc
        try:
            data = resp.json()
        except ValueError:
            data = None
        envelope = data if isinstance(data, dict) else {}
        # Vidu rejects with {code, reason, message, metadata.trace_id}, sometimes under HTTP 200
        rejected = bool(envelope.get("reason")) and envelope.get("code") not in (None, 0, 200)
        if resp.status_code >= 400 or rejected:
            reason = envelope.get("reason")
            message = envelope.get("message")
            if reason in _RATE_LIMITED:
                status = 429
            else:
                status = _map_status(resp.status_code) if resp.status_code >= 400 else 502
            raise ProviderRequestError(
                f"vidu returned HTTP {resp.status_code}"
                + (f": {reason}" if reason else "") + (f" ({message})" if message else ""),
                provider=self.name,
                status_code=status,
                details={
                    "upstream_status": resp.status_code,
                    "upstream_reason": reason,
                    "upstream_message": message,
                    "upstream_body": resp.text[:1000],
                },
            )
        if not isinstance(data, dict):
            raise ProviderRequestError(
                f"vidu returned a body that is not a JSON object (HTTP {resp.status_code})",
                provider=self.name,
                details={"upstream_status": resp.status_code, "upstream_body": resp.text[:1000]},
            )
        return data

    async def _create(self, client: httpx.AsyncClient, surface: str, body: dict[str, Any]) -> dict[str, Any]:
        data = await self._call(client, "POST", f"/ent/v2/{surface}", body)
        if not data.get("task_id"):
            raise ProviderRequestError(
                f"vidu {surface} returned no task_id", provider=self.name,
                details={"upstream_body": str(data)[:1000]},
            )
        return data

    # -- Video ---------------------------------------------------------------- #

    async def create_video_task(self, request: UnifiedVideoRequest) -> UnifiedVideoTask:
        surface, body = video_body(request)
        data = await self._create(self._client_video, surface, body)
        task_id = str(data["task_id"])
        if body.get("watermark") is True:
            task_id = _WATERMARKED + task_id
        return UnifiedVideoTask(
            task_id=task_id, provider=self.name, model=request.model,
            status=_STATE_MAP.get(data.get("state") or "", "pending"),  # type: ignore[arg-type]
            created_at=_epoch(data.get("created_at")),
        )

    async def get_video_task(self, task_id: str) -> UnifiedVideoTask:
        vidu_id, watermarked = _split_task_id(task_id)
        data = await self._call(self._client_video, "GET", f"/ent/v2/tasks/{vidu_id}/creations")
        state = data.get("state") or ""
        status = _STATE_MAP.get(state, "running")
        err_code = data.get("err_code") or None
        if status == "failed" and err_code == "UserCancelled":
            status = "cancelled"
        task = UnifiedVideoTask(
            task_id=task_id, provider=self.name, model=str(data.get("model") or ""),
            status=status,  # type: ignore[arg-type]
            raw=data,
        )
        creations = _creations(data)
        if status == "succeeded":
            for creation in creations:
                url = (creation.get("watermarked_url") if watermarked else None) or creation.get("url")
                if watermarked and url and url == creation.get("url"):
                    log.warning("vidu_watermarked_url_missing", task_id=vidu_id)
                if url:
                    task.video_urls.append(url)
            task.cover_url = next((c["cover_url"] for c in creations if c.get("cover_url")), None)
            if not task.video_urls:
                task.status = "failed"
                task.error = _error_text(err_code) or "vidu finished with no video"
        elif status in ("failed", "cancelled"):
            task.error = _error_text(err_code) or f"vidu task {state}"
        if task.status == "succeeded":
            # A failed task costs nothing (Vidu refunds it), so only a finished one reports its credits
            credits = data.get("credits")
            task.usage = VideoUsage(
                video_count=len(task.video_urls),
                extra={"credits": credits} if credits is not None else {},
            )
        return task

    # -- Image ---------------------------------------------------------------- #

    async def _generate_image(self, request: UnifiedImageRequest) -> UnifiedImageResponse:
        data = await self._create(self._client, "reference2image", image_body(request))
        task_id = str(data["task_id"])
        for _ in range(self._image_poll_attempts):
            await asyncio.sleep(self._image_poll_interval)
            result = await self._call(self._client, "GET", f"/ent/v2/tasks/{task_id}/creations")
            state = result.get("state")
            if state == "success":
                credits = result.get("credits")
                return UnifiedImageResponse(
                    created=int(time.time()),
                    data=[ImageData(url=c["url"]) for c in _creations(result) if c.get("url")],
                    model=request.model,
                    provider=self.name,
                    usage=ImageUsage(extra={"credits": credits}) if credits is not None else None,
                )
            if state == "failed":
                reason = _error_text(result.get("err_code")) or "no reason given"
                raise TaskFailedError(f"vidu image failed: {reason}", provider=self.name)
        raise ProviderTimeoutError(f"vidu image task {task_id} did not finish in time", provider=self.name)


__all__ = ["IMAGE_MODELS", "VIDEO_MODELS", "ImageModel", "Surface", "ViduProvider", "best_effort_family",
           "image_body", "video_body"]
