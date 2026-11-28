"""Tests for the Vidu provider (video and image).

The adapter talks to Vidu over ``httpx``; an ``httpx.MockTransport`` replaces its clients, so these tests assert the
surface and body each request builds and how task responses map back, with no network. The catalogue tests keep
``models/limits.py`` in step with the adapter's per-surface table.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any, Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from mm_gateway.best_effort import BEST_EFFORT_NATIVE, adapt_request, family_of
from mm_gateway.config import BackendConfig, KeyConfig, Settings
from mm_gateway.core.exceptions import (
    ProviderNotConfiguredError,
    ProviderRequestError,
    ProviderTimeoutError,
    TaskFailedError,
    UnsupportedFeatureError,
    ValidationError,
)
from mm_gateway.models.limits import limits_for
from mm_gateway.providers import vidu
from mm_gateway.providers.vidu import (
    IMAGE,
    IMAGE_MODELS,
    REFERENCE,
    START_END,
    TEXT,
    VIDEO_MODELS,
    ViduProvider,
    video_body,
)
from mm_gateway.registry import Registry
from mm_gateway.router import profile_for, score
from mm_gateway.schemas.image import UnifiedImageRequest
from mm_gateway.schemas.image import image_part as input_image
from mm_gateway.schemas.image import text_part as image_text
from mm_gateway.schemas.video import UnifiedVideoRequest, audio_part, image_part, text_part, video_part
from mm_gateway.server.app import create_app

BASE = "https://api.vidu.com"
FIRST = "https://img.test/first.png"
LAST = "https://img.test/last.png"


def _provider(**extra: Any) -> ViduProvider:
    return ViduProvider(BackendConfig(name="vidu", type="vidu", api_key="vk", extra=extra))


def _mount(provider: ViduProvider, handler: Callable[[httpx.Request], httpx.Response]) -> list[httpx.Request]:
    """Route both of the provider's clients through ``handler``; returns the requests it saw."""
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    for attr in ("_client", "_client_video"):
        setattr(provider, attr, httpx.AsyncClient(
            base_url=BASE, transport=httpx.MockTransport(record),
            headers={"Authorization": "Token vk", "Content-Type": "application/json"},
        ))
    return seen


def _body(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content) if request.content else {}


def _video(model: str, *parts: Any, **kw: Any) -> UnifiedVideoRequest:
    return UnifiedVideoRequest(model=model, content=list(parts), **kw)


def _created(task_id: str = "880001") -> httpx.Response:
    return httpx.Response(200, json={"task_id": task_id, "state": "created", "credits": 40,
                                     "created_at": "2026-11-28T03:00:00.5Z"})


def _create(model: str, *parts: Any, **kw: Any) -> tuple[Any, httpx.Request]:
    """Create a video task against a stub that accepts it; returns ``(task, the create request)``."""
    provider = _provider()
    seen = _mount(provider, lambda request: _created())
    task = asyncio.run(provider.create_video_task(_video(model, *parts, **kw)))
    return task, seen[0]


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #


class TestConstruction:
    def test_an_api_key_is_required(self) -> None:
        with pytest.raises(ProviderNotConfiguredError):
            ViduProvider(BackendConfig(name="vidu", type="vidu"))

    def test_token_auth_against_the_global_host_by_default(self) -> None:
        provider = _provider()
        for client in (provider._client, provider._client_video):
            assert str(client.base_url).rstrip("/") == BASE
            assert client.headers["Authorization"] == "Token vk"

    def test_the_video_host_follows_its_own_base_url(self) -> None:
        provider = ViduProvider(BackendConfig(name="vidu", type="vidu", api_key="vk", base_url="https://api.vidu.cn",
                                              extra={"video_base_url": "https://relay.test/vidu"}))
        assert str(provider._client.base_url).rstrip("/") == "https://api.vidu.cn"
        assert str(provider._client_video.base_url).rstrip("/") == "https://relay.test/vidu"

    def test_every_model_is_served(self) -> None:
        assert ViduProvider.video_models == list(VIDEO_MODELS)
        assert ViduProvider.image_models == ["viduq2", "viduq1"]
        assert _provider().supports_image and _provider().supports_video


# --------------------------------------------------------------------------- #
# Surfaces: the content parts pick the mode
# --------------------------------------------------------------------------- #


class TestSurfaces:
    def test_text_alone_is_text_to_video(self) -> None:
        task, request = _create("viduq3-pro", text_part("an astronaut in fog"), width=1920, height=1080,
                                duration=8, seed=7, generate_audio=False, callback_url="https://cb.test/vidu")
        assert request.method == "POST" and request.url.path == "/ent/v2/text2video"
        assert request.headers["Authorization"] == "Token vk"
        assert _body(request) == {
            "model": "viduq3-pro", "prompt": "an astronaut in fog", "duration": 8, "resolution": "1080p",
            "aspect_ratio": "16:9", "audio": False, "seed": 7, "callback_url": "https://cb.test/vidu",
        }
        assert task.task_id == "880001" and task.status == "pending" and task.provider == "vidu"
        assert task.created_at == int(datetime(2026, 11, 28, 3, 0, 0, tzinfo=UTC).timestamp())

    def test_a_first_frame_is_image_to_video_with_the_prompt_as_written(self) -> None:
        _, request = _create("viduq4-preview", text_part("the astronaut waves"), image_part(FIRST),
                             width=1920, height=1080)
        assert request.url.path == "/ent/v2/img2video"
        body = _body(request)
        assert body["images"] == [FIRST] and body["prompt"] == "the astronaut waves"
        # viduq4-preview recommends its own prompt by default; the client's prompt wins
        assert body["is_rec"] is False
        # The frame sets the shape: no aspect ratio on a frame surface
        assert "aspect_ratio" not in body and body["resolution"] == "1080p"

    def test_a_frame_without_a_prompt_leaves_the_recommendation_alone(self) -> None:
        _, request = _create("viduq3-turbo", image_part(FIRST))
        assert _body(request) == {"model": "viduq3-turbo", "images": [FIRST]}

    def test_first_and_last_frames_are_start_end(self) -> None:
        _, request = _create("viduq3-pro-fast", text_part("the bird flies off"), image_part(FIRST),
                             image_part(LAST, "last_frame"), generate_audio=True)
        assert request.url.path == "/ent/v2/start-end2video"
        body = _body(request)
        assert body["images"] == [FIRST, LAST] and body["audio"] is True and "is_rec" not in body

    def test_references_are_reference_to_video(self) -> None:
        _, request = _create("viduq3", text_part("[@1] and [@2] hug by the lake"),
                             image_part(FIRST, "reference_image"), image_part(LAST, "reference_image"),
                             ratio="adaptive", generate_audio=True)
        assert request.url.path == "/ent/v2/reference2video"
        body = _body(request)
        assert body["images"] == [FIRST, LAST] and body["aspect_ratio"] == "auto" and body["audio"] is True

    def test_reference_videos_and_voices_go_where_documented(self) -> None:
        _, request = _create("viduq2-pro", text_part("replace the car"), image_part(FIRST, "reference_image"),
                             video_part("https://vid.test/clip.mp4"))
        assert _body(request)["videos"] == ["https://vid.test/clip.mp4"]
        _, request = _create("viduq3-mix", text_part("she says hello"), image_part(FIRST, "reference_image"),
                             audio_part("https://aud.test/voice.mp3"))
        assert _body(request)["sounds"] == ["https://aud.test/voice.mp3"]

    def test_reference_media_a_model_does_not_document_is_dropped(self) -> None:
        _, request = _create("viduq3-turbo", text_part("p"), image_part(FIRST, "reference_image"),
                             video_part("https://vid.test/clip.mp4"), audio_part("https://aud.test/voice.mp3"))
        body = _body(request)
        assert body["images"] == [FIRST] and "videos" not in body and "sounds" not in body

    def test_frames_win_over_references(self) -> None:
        _, request = _create("viduq3-turbo", text_part("p"), image_part(FIRST),
                             image_part(LAST, "reference_image"), audio_part("https://aud.test/voice.mp3"))
        assert request.url.path == "/ent/v2/img2video"
        assert _body(request)["images"] == [FIRST]

    @pytest.mark.parametrize("model,parts", [
        ("viduq3", [text_part("p"), image_part(FIRST)]),                       # reference-only
        ("viduq2-turbo", [text_part("p")]),                                    # no text-to-video
        ("viduq3-pro", [text_part("p"), image_part(FIRST, "reference_image")]),  # no references
        ("viduq4-preview", [image_part(FIRST), image_part(LAST, "last_frame")]),  # no last frame
    ])
    def test_a_mode_the_model_lacks_is_refused_before_any_call(self, model: str, parts: list[Any]) -> None:
        provider = _provider()
        seen = _mount(provider, lambda request: _created())
        with pytest.raises(UnsupportedFeatureError, match=model):
            asyncio.run(provider.create_video_task(_video(model, *parts)))
        assert seen == []

    def test_a_last_frame_needs_a_first_frame(self) -> None:
        with pytest.raises(UnsupportedFeatureError, match="first_frame"):
            video_body(_video("viduq3-pro", text_part("p"), image_part(LAST, "last_frame")))

    def test_references_need_an_image(self) -> None:
        with pytest.raises(UnsupportedFeatureError, match="reference image"):
            video_body(_video("viduq3-mix", text_part("p"), audio_part("https://aud.test/voice.mp3")))

    @pytest.mark.parametrize("model,parts", [
        ("viduq3-pro", []),
        ("viduq3", [image_part(FIRST, "reference_image")]),
    ])
    def test_text_and_reference_surfaces_need_a_prompt(self, model: str, parts: list[Any]) -> None:
        with pytest.raises(ValidationError, match="prompt"):
            video_body(_video(model, *parts))

    def test_an_unknown_model_gets_the_fields_as_asked(self) -> None:
        surface, body = video_body(_video("viduq5", text_part("p"), duration=7.6, resolution="720P", ratio="21:9",
                                          generate_audio=True, watermark=True, motion_intensity=10))
        assert surface == TEXT
        assert body == {"model": "viduq5", "prompt": "p", "duration": 8, "resolution": "720p",
                        "aspect_ratio": "21:9", "audio": True, "watermark": True}


# --------------------------------------------------------------------------- #
# Values: moved to the nearest the surface takes, sent only where documented
# --------------------------------------------------------------------------- #


class TestValues:
    @pytest.mark.parametrize("model,parts,asked,sent", [
        ("viduq3-turbo", [text_part("p"), image_part(FIRST, "reference_image")], 2, 3),  # references start at 3 s
        ("viduq3-turbo", [text_part("p")], 2, 2),
        ("viduq2", [text_part("p")], 16, 10),
        ("viduq1", [text_part("p")], 8, 5),
        ("vidu2.0", [image_part(FIRST)], 5, 4),
        ("vidu2.0", [image_part(FIRST)], 6, 8),  # a tie goes to the longer
    ])
    def test_duration(self, model: str, parts: list[Any], asked: float, sent: int) -> None:
        _, body = video_body(_video(model, *parts, duration=asked))
        assert body["duration"] == sent

    def test_vidu2_makes_eight_seconds_at_720p_only(self) -> None:
        _, body = video_body(_video("vidu2.0", image_part(FIRST), duration=8, resolution="1080p"))
        assert body["duration"] == 8 and body["resolution"] == "720p"

    @pytest.mark.parametrize("model,kw,sent", [
        ("viduq4-preview", {"resolution": "4k"}, "4K"),
        ("viduq4-preview", {"resolution": "2160p"}, "4K"),
        ("viduq4-preview", {"width": 2560, "height": 1440}, "2K"),
        ("viduq3-pro", {"width": 3840, "height": 2160}, "1080p"),
        ("viduq3-pro", {"width": 960, "height": 960}, "720p"),  # tiers match by area, not the short side
        ("viduq3-pro", {"resolution": "480p"}, "540p"),
        ("viduq3-pro-fast", {"resolution": "540p"}, "720p"),
        ("viduq2-turbo", {"resolution": "360p"}, "540p"),  # 360p is start-end only on Q2
    ])
    def test_resolution(self, model: str, kw: dict[str, Any], sent: str) -> None:
        parts = [image_part(FIRST)] if model in ("viduq4-preview", "viduq3-pro-fast", "viduq2-turbo") else []
        _, body = video_body(_video(model, text_part("p"), *parts, **kw))
        assert body["resolution"] == sent

    def test_360p_on_q2_first_last_frames(self) -> None:
        _, body = video_body(_video("viduq2-turbo", image_part(FIRST), image_part(LAST, "last_frame"),
                                    resolution="360p"))
        assert body["resolution"] == "360p"

    @pytest.mark.parametrize("model,ratio,sent", [
        ("viduq3-pro", "21:9", "16:9"),
        ("viduq3-pro", "2:3", "3:4"),
        ("viduq3-pro", "adaptive", None),  # text-to-video has no auto
        ("viduq3-drama", "4:3", "16:9"),
    ])
    def test_ratio(self, model: str, ratio: str, sent: str | None) -> None:
        parts = [image_part(FIRST, "reference_image")] if model == "viduq3-drama" else []
        _, body = video_body(_video(model, text_part("p"), *parts, ratio=ratio))
        assert body.get("aspect_ratio") == sent

    def test_the_audio_switch_only_where_documented(self) -> None:
        frames = (image_part(FIRST), image_part(LAST, "last_frame"))
        assert video_body(_video("viduq3-pro", *frames, generate_audio=False))[1]["audio"] is False
        assert "audio" not in video_body(_video("viduq2-pro", *frames, generate_audio=False))[1]
        assert "audio" not in video_body(_video("viduq3-mix", text_part("p"), image_part(FIRST, "reference_image"),
                                                generate_audio=False))[1]

    def test_q1_takes_a_watermark_and_movement_amplitude(self) -> None:
        _, body = video_body(_video("viduq1", image_part(FIRST), watermark=True, motion_intensity=100, seed=3))
        assert body["watermark"] is True and body["movement_amplitude"] == "medium" and body["seed"] == 3
        _, body = video_body(_video("viduq1", text_part("p"), motion_intensity=100))
        assert "movement_amplitude" not in body  # Q1 text-to-video has no movement amplitude

    def test_a_watermark_is_not_sent_where_undocumented(self) -> None:
        assert "watermark" not in video_body(_video("viduq3-pro", text_part("p"), watermark=True))[1]

    def test_extra_knobs_are_forwarded(self) -> None:
        _, body = video_body(_video("viduq3-pro", text_part("p"), extra={"off_peak": True, "payload": "job-7"}))
        assert body["off_peak"] is True and body["payload"] == "job-7"


# --------------------------------------------------------------------------- #
# Task lifecycle
# --------------------------------------------------------------------------- #


def _poll(payload: dict[str, Any], task_id: str = "880001", status_code: int = 200) -> tuple[Any, httpx.Request]:
    provider = _provider()
    seen = _mount(provider, lambda request: httpx.Response(status_code, json=payload))
    task = asyncio.run(provider.get_video_task(task_id))
    return task, seen[0]


class TestTaskLifecycle:
    @pytest.mark.parametrize("state,status", [
        ("created", "pending"), ("queueing", "pending"), ("processing", "running"), ("something-new", "running"),
    ])
    def test_unfinished_states(self, state: str, status: str) -> None:
        task, request = _poll({"id": "880001", "state": state, "creations": []})
        assert request.method == "GET" and request.url.path == "/ent/v2/tasks/880001/creations"
        assert task.status == status and task.video_urls == [] and task.error is None

    def test_success_returns_the_video_and_its_cover(self) -> None:
        task, _ = _poll({"id": "880001", "state": "success", "err_code": "", "credits": 80, "creations": [
            {"id": "c1", "url": "https://out.test/v.mp4", "cover_url": "https://out.test/c.jpg",
             "watermarked_url": "https://out.test/wm.mp4"}]})
        assert task.status == "succeeded"
        assert task.video_urls == ["https://out.test/v.mp4"] and task.cover_url == "https://out.test/c.jpg"
        assert task.usage is not None and task.usage.video_count == 1 and task.usage.extra == {"credits": 80}

    def test_a_watermarked_task_returns_the_watermarked_copy(self) -> None:
        task, create = _create("viduq1", text_part("p"), watermark=True)
        assert _body(create)["watermark"] is True and task.task_id == "wm:880001"
        polled, request = _poll({"state": "success", "creations": [
            {"url": "https://out.test/v.mp4", "watermarked_url": "https://out.test/wm.mp4"}]}, task_id=task.task_id)
        assert request.url.path == "/ent/v2/tasks/880001/creations"
        assert polled.task_id == "wm:880001" and polled.video_urls == ["https://out.test/wm.mp4"]

    def test_a_task_without_a_watermark_is_not_marked(self) -> None:
        task, _ = _create("viduq1", text_part("p"), watermark=False)
        assert task.task_id == "880001"

    def test_a_failure_says_why(self) -> None:
        task, _ = _poll({"state": "failed", "err_code": "CreationPolicyViolation", "creations": []})
        assert task.status == "failed"
        assert task.error == "CreationPolicyViolation: the generated content was blocked by content moderation"
        task, _ = _poll({"state": "failed", "err_code": "SomethingNew"})
        assert task.error == "SomethingNew"

    def test_a_cancelled_task_is_cancelled(self) -> None:
        task, _ = _poll({"state": "failed", "err_code": "UserCancelled"})
        assert task.status == "cancelled" and "cancelled" in task.error

    def test_success_with_nothing_to_show_failed(self) -> None:
        task, _ = _poll({"state": "success", "creations": [{"id": "c1", "url": ""}]})
        assert task.status == "failed" and task.video_urls == [] and task.error


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


def _create_against(response: httpx.Response | Exception) -> Exception:
    provider = _provider()

    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        return response

    _mount(provider, handler)
    with pytest.raises(Exception) as info:
        asyncio.run(provider.create_video_task(_video("viduq3-pro", text_part("p"))))
    return info.value


class TestErrors:
    def test_a_rejection_carries_vidus_reason(self) -> None:
        exc = _create_against(httpx.Response(400, json={
            "code": 400, "reason": "FieldInvalid", "message": "invalid field: duration",
            "metadata": {"trace_id": "t-1"}}))
        assert isinstance(exc, ProviderRequestError) and exc.status_code == 502
        assert "FieldInvalid" in exc.message and "invalid field: duration" in exc.message
        assert exc.details["upstream_reason"] == "FieldInvalid" and exc.details["upstream_status"] == 400

    @pytest.mark.parametrize("response", [
        httpx.Response(429, json={"code": 429, "reason": "TooManyRequests", "message": "slow down"}),
        httpx.Response(400, json={"code": 400, "reason": "QuotaExceeded", "message": "concurrency"}),
    ])
    def test_throttling_is_a_rate_limit(self, response: httpx.Response) -> None:
        exc = _create_against(response)
        assert isinstance(exc, ProviderRequestError) and exc.status_code == 429

    def test_a_rejection_under_http_200(self) -> None:
        exc = _create_against(httpx.Response(200, json={"code": 400, "reason": "BadRequest", "message": "no"}))
        assert isinstance(exc, ProviderRequestError) and "BadRequest" in exc.message

    def test_a_success_code_is_not_a_rejection(self) -> None:
        provider = _provider()
        _mount(provider, lambda request: httpx.Response(200, json={"code": 0, "reason": "", "task_id": "t1"}))
        task = asyncio.run(provider.create_video_task(_video("viduq3-pro", text_part("p"))))
        assert task.task_id == "t1"

    def test_an_answer_without_a_task_id(self) -> None:
        exc = _create_against(httpx.Response(200, json={"state": "created"}))
        assert isinstance(exc, ProviderRequestError) and "task_id" in exc.message

    def test_a_body_that_is_not_json(self) -> None:
        exc = _create_against(httpx.Response(502, text="<html>bad gateway</html>"))
        assert isinstance(exc, ProviderRequestError) and exc.status_code == 502
        exc = _create_against(httpx.Response(200, text="ok"))
        assert isinstance(exc, ProviderRequestError) and "JSON" in exc.message

    def test_transport_failures(self) -> None:
        assert isinstance(_create_against(httpx.ReadTimeout("slow")), ProviderTimeoutError)
        assert isinstance(_create_against(httpx.ConnectError("down")), ProviderRequestError)


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #


def _image_run(request: UnifiedImageRequest, *polls: dict[str, Any]) -> tuple[Any, list[httpx.Request]]:
    """Create and poll a synthetic image task against ``reference2image`` plus the given task polls."""
    provider = _provider()
    provider._image_poll_interval = 0
    answers = iter(polls)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return _created("img-1")
        return httpx.Response(200, json=next(answers))

    seen = _mount(provider, handler)

    async def run() -> Any:
        task = await provider.create_image_task(request)
        return await provider.get_image_task(task.task_id)

    return asyncio.run(run()), seen


class TestImages:
    def test_text_to_image_is_polled_to_completion(self) -> None:
        task, seen = _image_run(
            UnifiedImageRequest(model="viduq2", content=[image_text("a lighthouse at dusk")], aspect_ratio="16:9",
                                width=3840, height=2160, seed=5),
            {"state": "processing"},
            {"state": "success", "credits": 10, "creations": [{"url": "https://out.test/i.png"}]},
        )
        create, *polls = seen
        assert create.url.path == "/ent/v2/reference2image"
        assert _body(create) == {"model": "viduq2", "prompt": "a lighthouse at dusk", "seed": 5,
                                 "aspect_ratio": "16:9", "resolution": "4K"}
        assert [p.url.path for p in polls] == ["/ent/v2/tasks/img-1/creations"] * 2
        assert task.status == "succeeded" and [i.url for i in task.images] == ["https://out.test/i.png"]

    def test_an_edit_keeps_its_source_shape(self) -> None:
        task, seen = _image_run(
            UnifiedImageRequest(model="viduq2", content=[image_text("make it night"),
                                                         input_image(data="AAAA", mime_type="image/jpeg")]),
            {"state": "success", "creations": [{"url": "https://out.test/i.png"}]},
        )
        body = _body(seen[0])
        assert body["images"] == ["data:image/jpeg;base64,AAAA"] and body["aspect_ratio"] == "auto"
        assert task.status == "succeeded"

    def test_viduq1_makes_images_from_references_only(self) -> None:
        provider = _provider()
        provider._image_poll_interval = 0
        _mount(provider, lambda request: _created())

        async def run() -> Any:
            task = await provider.create_image_task(UnifiedImageRequest(model="viduq1", content=[image_text("p")]))
            return await provider.get_image_task(task.task_id)

        with pytest.raises(UnsupportedFeatureError, match="references only"):
            asyncio.run(run())

    def test_a_failed_image_says_why(self) -> None:
        with pytest.raises(TaskFailedError, match="TaskPromptPolicyViolation"):
            _image_run(UnifiedImageRequest(model="viduq2", content=[image_text("p")]),
                       {"state": "failed", "err_code": "TaskPromptPolicyViolation"})

    def test_an_image_needs_a_prompt(self) -> None:
        with pytest.raises(ValidationError, match="prompt"):
            vidu.image_body(UnifiedImageRequest(model="viduq2", content=[input_image("https://img.test/a.png")]))


# --------------------------------------------------------------------------- #
# Catalogue, best effort and routing
# --------------------------------------------------------------------------- #


def _numeric(ratios: tuple[str, ...]) -> set[str]:
    return {r for r in ratios if ":" in r}


class TestCatalogue:
    @pytest.mark.parametrize("model", list(VIDEO_MODELS))
    def test_limits_match_the_adapters_surfaces(self, model: str) -> None:
        surfaces = VIDEO_MODELS[model]
        limits = limits_for(model, "video")
        assert limits.modality == "video" and limits.source_urls
        assert limits.supports_first_frame is (IMAGE in surfaces or START_END in surfaces)
        assert limits.supports_last_frame is (START_END in surfaces)
        assert limits.supports_reference_image is (REFERENCE in surfaces)
        assert limits.supports_reference_video is any(s.videos for s in surfaces.values())
        assert limits.supports_reference_audio is any(s.sounds for s in surfaces.values())
        assert limits.min_input_images == (None if TEXT in surfaces else 1)
        assert limits.min_duration_seconds == min(min(s.seconds) for s in surfaces.values())
        assert limits.max_duration_seconds == max(max(s.seconds) for s in surfaces.values())
        assert set(limits.supported_sizes) == {r for s in surfaces.values() for r in s.resolutions}
        assert set(limits.aspect_ratios) == {r for s in surfaces.values() for r in _numeric(s.ratios)}
        assert limits.exclusive_frames_and_references is (
            True if limits.supports_first_frame and limits.supports_reference_image else None)
        if any(s.audio for s in surfaces.values()):
            assert limits.supports_audio_output is True
        assert limits.supports_negative_prompt is False

    @pytest.mark.parametrize("model", list(IMAGE_MODELS))
    def test_image_limits_live_beside_the_video_ones(self, model: str) -> None:
        spec = IMAGE_MODELS[model]
        image = limits_for(model, "image")
        assert image.modality == "image" and limits_for(model, "video").modality == "video"
        assert image.max_input_images == spec.max_images
        assert (image.min_input_images or 0) == spec.min_images
        assert set(image.aspect_ratios) == _numeric(spec.ratios)
        assert image.supported_sizes == spec.resolutions

    @pytest.mark.parametrize("model", list(VIDEO_MODELS))
    def test_best_effort_carries_what_the_surfaces_document(self, model: str) -> None:
        surfaces = VIDEO_MODELS[model].values()
        expected = {"seed"}
        expected |= {"generate_audio"} if any(s.audio for s in surfaces) else set()
        expected |= {"watermark"} if any(s.watermark for s in surfaces) else set()
        expected |= {"motion_intensity"} if any(s.movement for s in surfaces) else set()
        assert BEST_EFFORT_NATIVE["video"][family_of("vidu", model, "video")] == expected

    def test_best_effort_says_in_words_what_vidu_has_no_field_for(self) -> None:
        request = _video("viduq3-mix", text_part("two friends talk"), image_part(FIRST, "reference_image"),
                         negative_prompt="text, watermark", generate_audio=False, camera_fixed=True, seed=4)
        adapted, adjustments = adapt_request(request, "vidu", "video", limits_for("viduq3-mix", "video"))
        prompt = adapted.prompt() or ""
        assert "Avoid: text, watermark." in prompt and "Silent" in prompt and "camera stays fixed" in prompt
        assert adapted.seed == 4 and adapted.negative_prompt is None
        assert {a.parameter for a in adjustments if a.action == "merged"} >= {"negative_prompt", "generate_audio"}

    def test_an_image_output_count_fans_out(self) -> None:
        request = UnifiedImageRequest(model="viduq2", content=[image_text("p")], n=3)
        adapted, _ = adapt_request(request, "vidu", "image", limits_for("viduq2", "image"))
        assert adapted.fan_out == 3 and adapted.n is None

    @pytest.mark.parametrize("model,fits", [
        ("viduq3-pro", True), ("viduq3-turbo", True), ("viduq2", True), ("viduq1", True),
        ("viduq3", False), ("viduq4-preview", False), ("viduq2-turbo", False), ("vidu2.0", False),
    ])
    def test_a_text_only_request_routes_to_text_to_video_models(self, model: str, fits: bool) -> None:
        profile = profile_for(_video("auto", text_part("p")))
        assert score(profile, limits_for(model, "video"), backend_index=0, model_index=0).fits is fits

    def test_an_image_routes_to_the_models_that_take_it(self) -> None:
        first_frame = profile_for(_video("auto", text_part("p"), image_part(FIRST)))
        assert score(first_frame, limits_for("viduq2-turbo", "video"), backend_index=0, model_index=0).fits
        assert not score(first_frame, limits_for("viduq3", "video"), backend_index=0, model_index=0).fits
        text_to_image = profile_for(UnifiedImageRequest(model="auto", content=[image_text("p")]))
        assert score(text_to_image, limits_for("viduq2", "image"), backend_index=0, model_index=0).fits
        assert not score(text_to_image, limits_for("viduq1", "image"), backend_index=0, model_index=0).fits


# --------------------------------------------------------------------------- #
# Wiring: registry and configuration
# --------------------------------------------------------------------------- #


class TestWiring:
    def test_the_registry_builds_a_vidu_backend(self) -> None:
        registry = Registry(Settings(backends=[BackendConfig(name="vidu-main", type="vidu", api_key="vk")],
                                     keys=[KeyConfig(id="k", key="")]))
        provider, model, backend = registry.resolve("gateway-video-vidu", modality="video")
        assert isinstance(provider, ViduProvider) and model == "viduq3-turbo" and backend == "vidu-main"
        assert registry.resolve("gateway-image-vidu", modality="image")[1] == "viduq2"
        # One id, two modalities
        assert registry.resolve("viduq2", modality="image")[1] == "viduq2"
        assert registry.resolve("viduq2", modality="video")[1] == "viduq2"
        listed = {(m["id"], m["modality"]) for m in registry.list_public_models()}
        assert {("viduq2", "image"), ("viduq2", "video"), ("viduq4-preview", "video")} <= listed
        limits = {(m["id"], m["modality"]): m["limits"] for m in registry.list_model_limits()}
        assert limits[("viduq1", "image")]["min_input_images"] == 1
        assert limits[("viduq1", "video")]["max_duration_seconds"] == 5

    def test_requests_through_the_api(self) -> None:
        """The public API to Vidu and back: routing, best effort, the surface, the poll and the normalized task."""
        settings = Settings(backends=[BackendConfig(name="vidu", type="vidu", api_key="vk")],
                            keys=[KeyConfig(id="test", key="")], max_sync_wait=5.0, poll_interval=0.01)
        app = create_app(settings)
        provider = app.state.registry.backends["vidu"]
        provider._image_poll_interval = 0

        def upstream(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return _created("t-" + request.url.path.rsplit("/", 1)[-1])
            if request.url.path == "/ent/v2/tasks/t-reference2image/creations":
                return httpx.Response(200, json={"state": "success", "creations": [{"url": "https://out.test/i.png"}]})
            return httpx.Response(200, json={"state": "success", "credits": 60, "creations": [
                {"url": "https://out.test/v.mp4", "cover_url": "https://out.test/c.jpg"}]})

        seen = _mount(provider, upstream)
        with TestClient(app) as client:
            video = client.post("/v1/videos", json={
                "model": "gateway-video-vidu",
                "input": [{"type": "text", "text": "a red fox in snow"},
                          {"type": "image", "uri": FIRST, "role": "first_frame"},
                          {"type": "image", "uri": LAST, "role": "last_frame"}],
                "parameters": {"duration_seconds": 20, "dimensions": {"width": 1280, "height": 720},
                               "negative_prompt": "blur", "include_audio": False},
            })
            image = client.post("/v1/images", json={
                "model": "viduq2", "input": [{"type": "text", "text": "a fox, ink painting"}],
                "parameters": {"dimensions": {"width": 1024, "height": 1024}},
            })
            assert video.status_code in (200, 202), video.text
            assert image.status_code in (200, 202), image.text
            done = {}
            for name, created in (("video", video), ("image", image)):
                for _ in range(200):
                    body = client.get(created.headers["location"]).json()
                    if body["status"] in ("succeeded", "failed"):
                        break
                done[name] = body
        assert done["video"]["status"] == "succeeded", done["video"]
        assert done["video"]["outputs"] == [{"uri": "https://out.test/v.mp4", "cover_uri": "https://out.test/c.jpg"}]
        assert done["image"]["status"] == "succeeded", done["image"]
        assert done["image"]["outputs"][0]["uri"] == "https://out.test/i.png"
        creates = {r.url.path: _body(r) for r in seen if r.method == "POST"}
        # Best effort moved the 20 s to viduq3-turbo's 16 and said the negative prompt in words
        assert creates["/ent/v2/start-end2video"] == {
            "model": "viduq3-turbo", "images": [FIRST, LAST], "prompt": "a red fox in snow\nAvoid: blur.",
            "duration": 16, "resolution": "720p", "audio": False,
        }
        assert creates["/ent/v2/reference2image"] == {
            "model": "viduq2", "prompt": "a fox, ink painting", "aspect_ratio": "1:1", "resolution": "1080p",
        }

    def test_the_env_layout_registers_vidu(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MM_GATEWAY_CONFIG", raising=False)
        for suffix in ("API_KEY", "BASE_URL", "MODEL", "IMAGE_API_KEY", "IMAGE_BASE_URL", "IMAGE_MODEL",
                       "VIDEO_API_KEY", "VIDEO_BASE_URL", "VIDEO_MODEL", "OUTBOUND_PROXY"):
            monkeypatch.delenv(f"VIDU_{suffix}", raising=False)
        monkeypatch.setenv("VIDU_VIDEO_API_KEY", "vk")
        monkeypatch.setenv("VIDU_VIDEO_BASE_URL", "https://api.vidu.cn")
        monkeypatch.setenv("VIDU_VIDEO_MODEL", "viduq3-pro")
        backend = next(b for b in Settings.from_env().backends if b.type == "vidu")
        assert backend.name == "vidu" and backend.api_key == "vk"
        assert backend.base_url == "https://api.vidu.cn" and backend.extra["video_model"] == "viduq3-pro"
