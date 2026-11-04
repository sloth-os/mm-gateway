"""Shared ``google-genai`` image/video surface for the AI Studio and Vertex backends.

Both the ``google`` (AI Studio / Generative Language) and ``vertex`` (Vertex AI
Enterprise Agent Platform) backends talk to the *same* ``google-genai`` SDK —
Imagen for image, Veo (a long-running operation) for video. Only the
``genai.Client`` construction differs (AI Studio: ``api_key`` + the
``generativelanguage`` host; Vertex: ``vertexai=True`` + api-key or ADC + the
``aiplatform`` host). The request/response shapes the SDK exposes are identical
in both modes, so the generation logic is shared here and mixed into both
provider classes.

The mixin holds no state of its own; it relies on the subclass setting
``self._client`` and ``self._client_video`` (two SDK clients, one per modality
so an operator can pin image and video at different endpoints) and
``self.name`` in ``__init__``.
"""

from __future__ import annotations

import base64
import mimetypes
import time
from typing import Any

import httpx
from google.genai import types

from mm_gateway.core.exceptions import ProviderRequestError
from mm_gateway.providers._dimensions import aspect_ratio, image_resolution, video_resolution
from mm_gateway.providers._http import proxy_kwargs
from mm_gateway.schemas.image import (
    ImageData,
    ImageImagePart,
    ImageUsage,
    UnifiedImageRequest,
    UnifiedImageResponse,
)
from mm_gateway.schemas.video import UnifiedVideoRequest, UnifiedVideoTask


def _content_image(part: ImageImagePart) -> types.Part:
    """A ``generate_content`` part for an input image: inline bytes for base64 or a data URL, else its URI."""
    if part.data:
        return types.Part.from_bytes(data=base64.b64decode(part.data), mime_type=part.mime_type or "image/png")
    url = part.url or ""
    if url.startswith("data:"):
        header, _, data = url.partition(",")
        return types.Part.from_bytes(data=base64.b64decode(data),
                                     mime_type=header[5:].split(";", 1)[0] or "image/png")
    return types.Part.from_uri(file_uri=url, mime_type=part.mime_type or mimetypes.guess_type(url)[0] or "image/png")


class GenaiImageVideoMixin:
    """Imagen image + Veo video generation over the ``google-genai`` SDK.

    Subclasses must set ``self._client`` / ``self._client_video`` (the image and
    video SDK clients) and ``self.name`` in ``__init__``, and call
    ``super().__init__(backend)``.
    """

    name: str  # set by the concrete provider subclass

    async def _generate_image(self, request: UnifiedImageRequest) -> UnifiedImageResponse:
        model = request.model
        try:
            if model.startswith("gemini"):
                return await self._generate_content_image(request)
            return await self._generate_imagen(request)
        except Exception as exc:
            raise ProviderRequestError(f"{self.name} image failed: {exc}", provider=self.name) from exc

    async def _generate_imagen(self, request: UnifiedImageRequest) -> UnifiedImageResponse:
        cfg_fields: dict[str, Any] = {}
        if request.n:
            cfg_fields["number_of_images"] = request.n
        if ratio := aspect_ratio(request):
            cfg_fields["aspect_ratio"] = ratio
        if request.negative_prompt:
            cfg_fields["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            cfg_fields["seed"] = request.seed
        if request.guidance_scale is not None:
            cfg_fields["guidance_scale"] = request.guidance_scale
        if request.output_format:
            cfg_fields["output_mime_type"] = f"image/{request.output_format}"
        if request.output_compression is not None:
            cfg_fields["output_compression_quality"] = request.output_compression
        if request.watermark is not None:
            cfg_fields["add_watermark"] = request.watermark
        if size := request.resolution or (image_resolution(request) if request.width else None):
            cfg_fields["image_size"] = size.strip().upper()
        cfg_fields.update(request.extra)
        config = types.GenerateImagesConfig(**cfg_fields)

        resp = await self._client.aio.models.generate_images(
            model=request.model, prompt=request.prompt() or "", config=config
        )
        data: list[ImageData] = []
        for gen in resp.generated_images or []:
            img = gen.image
            b64 = base64.b64encode(img.image_bytes).decode() if img.image_bytes else None
            data.append(ImageData(b64_json=b64, media_type=getattr(img, "mime_type", None) or "image/png"))
        return UnifiedImageResponse(
            created=int(time.time()), data=data, model=request.model,
            provider=self.name, usage=ImageUsage(),
        )

    async def _generate_content_image(self, request: UnifiedImageRequest) -> UnifiedImageResponse:
        image_config = types.ImageConfig()
        if ratio := aspect_ratio(request):
            image_config.aspect_ratio = ratio
        if size := request.resolution or (image_resolution(request) if request.width else None):
            # Gemini 3 image sizes are uppercase tokens (1K, 2K, 4K); lowercase ones are rejected.
            image_config.image_size = size.strip().upper()
        if self.name == "vertex":
            # The Gemini API's SDK raises on these
            if request.output_format:
                image_config.output_mime_type = f"image/{request.output_format}"
            if request.output_compression is not None:
                image_config.output_compression_quality = request.output_compression
        config = types.GenerateContentConfig(response_modalities=["IMAGE"], image_config=image_config, seed=request.seed)
        # The input images (references to edit or compose; up to 14 on Gemini 3) follow the prompt.
        images = [_content_image(p) for p in request.input_images()]
        contents: Any = [request.prompt() or "", *images] if images else request.prompt() or ""
        resp = await self._client.aio.models.generate_content(
            model=request.model, contents=contents, config=config
        )
        data: list[ImageData] = []
        for cand in resp.candidates or []:
            for part in (cand.content.parts or []):
                if part.inline_data and part.inline_data.data:
                    b64 = base64.b64encode(part.inline_data.data).decode()
                    data.append(ImageData(b64_json=b64, media_type=part.inline_data.mime_type or "image/png"))
        return UnifiedImageResponse(
            created=int(time.time()), data=data, model=request.model,
            provider=self.name, usage=ImageUsage(),
        )

    async def _video_image(self, url: str) -> types.Image:
        """A Veo input image: inline bytes for a data URL, ``gcs_uri`` for ``gs://``, else the fetched bytes.

        ``types.Image`` takes bytes or a Cloud Storage URI only, so an http(s) image is downloaded through the
        backend's outbound proxy.
        """
        if url.startswith("data:"):
            header, _, data = url.partition(",")
            return types.Image(image_bytes=base64.b64decode(data),
                               mime_type=header[5:].split(";", 1)[0] or "image/png")
        if url.startswith("gs://"):
            return types.Image(gcs_uri=url, mime_type=mimetypes.guess_type(url)[0] or "image/png")
        try:
            async with httpx.AsyncClient(timeout=60.0, **proxy_kwargs(getattr(self, "_proxy_url", None))) as c:
                resp = await c.get(url)
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"{self.name} could not fetch input image {url}: {exc}",
                                       provider=self.name, status_code=400) from exc
        mime = resp.headers.get("content-type", "").split(";", 1)[0]
        return types.Image(image_bytes=resp.content,
                           mime_type=mime or mimetypes.guess_type(url)[0] or "image/png")

    async def create_video_task(self, request: UnifiedVideoRequest) -> UnifiedVideoTask:
        source_fields: dict[str, Any] = {}
        if request.prompt():
            source_fields["prompt"] = request.prompt()
        if request.first_image():
            source_fields["image"] = await self._video_image(request.first_image())
        source = types.GenerateVideosSource(**source_fields)

        cfg: dict[str, Any] = {}
        if ratio := aspect_ratio(request):
            cfg["aspect_ratio"] = ratio
        if resolution := video_resolution(request):
            cfg["resolution"] = resolution
        if request.duration is not None:
            cfg["duration_seconds"] = int(request.duration)
        if request.negative_prompt:
            cfg["negative_prompt"] = request.negative_prompt
        if request.prompt_extend is not None:
            cfg["enhance_prompt"] = request.prompt_extend
        if self.name == "vertex":
            # The Gemini API's SDK raises on these: best_effort.py says what it can of them in the prompt
            if request.seed is not None:
                cfg["seed"] = request.seed
            if request.generate_audio is not None:
                cfg["generate_audio"] = request.generate_audio
            if request.fps is not None:
                cfg["fps"] = request.fps
        if request.last_image():
            cfg["last_frame"] = await self._video_image(request.last_image())
        if references := request.reference_images():
            # Veo 3.1 takes up to three "asset" reference images (subjects to keep consistent).
            cfg["reference_images"] = [
                types.VideoGenerationReferenceImage(image=await self._video_image(url), reference_type="ASSET")
                for url in references
            ]
        cfg.update(request.extra)
        config = types.GenerateVideosConfig(**cfg)

        try:
            op = await self._client_video.aio.models.generate_videos(
                model=request.model, source=source, config=config
            )
        except Exception as exc:
            raise ProviderRequestError(f"{self.name} video create failed: {exc}", provider=self.name) from exc
        return UnifiedVideoTask(
            task_id=op.name or op.response and "unknown",
            provider=self.name, model=request.model, status="pending",
            raw={"operation_name": op.name},
        )

    async def get_video_task(self, task_id: str) -> UnifiedVideoTask:
        # Reconstruct a handle for the LRO so we can poll by name (``types.Operation`` is an abstract base; the
        # SDK's operations.get supports GenerateVideosOperation).
        op = types.GenerateVideosOperation(name=task_id)
        try:
            op = await self._client_video.aio.operations.get(op)
        except Exception as exc:
            raise ProviderRequestError(f"{self.name} video poll failed: {exc}", provider=self.name) from exc
        status: str = "running" if not op.done else "succeeded"
        task = UnifiedVideoTask(task_id=task_id, provider=self.name, model="", status=status)  # type: ignore[arg-type]
        if not op.done:
            return task
        if getattr(op, "error", None):
            task.status = "failed"
            task.error = str(op.error)
            return task
        response = op.response
        urls: list[str] = []
        for v in (getattr(response, "generated_videos", None) or []):
            if v.video and v.video.uri:
                urls.append(v.video.uri)
            elif v.video and v.video.video_bytes:
                # Vertex returns the video itself unless it is told where to store it
                mime = v.video.mime_type or "video/mp4"
                urls.append(f"data:{mime};base64,{base64.b64encode(v.video.video_bytes).decode()}")
        task.video_urls = urls
        if not urls:
            task.status = "failed"
            reasons = getattr(response, "rai_media_filtered_reasons", None)
            task.error = f"filtered: {'; '.join(reasons)}" if reasons else "the provider finished with no video"
        return task
