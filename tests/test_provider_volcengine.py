"""Tests for the Volcengine Ark provider (Seedream image + Seedance video).

The provider talks to ``AsyncArk``; we swap a fake Ark client onto it so no
network calls are made. The provider reads responses via ``getattr``, so plain
``SimpleNamespace`` objects stand in for the SDK's pydantic models.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from mm_gateway.config import BackendConfig
from mm_gateway.core.exceptions import ProviderNotConfiguredError, ProviderRequestError
from mm_gateway.providers import volcengine as volc_mod
from mm_gateway.providers.volcengine import VolcengineProvider
from mm_gateway.schemas.image import UnifiedImageRequest
from mm_gateway.schemas.image import image_part as image_image_part
from mm_gateway.schemas.image import text_part as image_text_part
from mm_gateway.schemas.video import (
    UnifiedVideoRequest,
    audio_part,
    image_part,
    text_part,
    video_part,
)


class FakeTasks:
    def __init__(self) -> None:
        self.create_calls: list[dict[str, Any]] = []
        self.get_calls: list[str] = []
        self._next_results: list[Any] = []

    async def create(self, **kwargs: Any) -> Any:
        self.create_calls.append(kwargs)
        return SimpleNamespace(id="ark-task-1", safety_identifier=None)

    async def get(self, *, task_id: str) -> Any:
        self.get_calls.append(task_id)
        if self._next_results:
            return self._next_results.pop(0)
        return SimpleNamespace(id=task_id, model="doubao-seedance-2-0-260128", status="running")

    def queue(self, result: Any) -> None:
        self._next_results.append(result)


class FakeArk:
    def __init__(self) -> None:
        self.content_generation = SimpleNamespace(tasks=FakeTasks())
        self.image_calls: list[dict[str, Any]] = []
        self.image_options: list[Any] = []

    async def post(self, path: str, *, body: dict[str, Any], cast_to: Any, options: Any = None) -> Any:
        # The image body is posted as is (images.generate would add every unset argument as null)
        assert path == "/images/generations"
        self.image_calls.append(body)
        self.image_options.append(options)
        return SimpleNamespace(
            data=[SimpleNamespace(url="https://ark.test/img.png", b64_json=None)],
            usage=SimpleNamespace(total_tokens=12),
            created_at=1700000000,
        )


@pytest.fixture
def provider() -> VolcengineProvider:
    p = VolcengineProvider(BackendConfig(name="volcengine", type="volcengine", api_key="ark-key"))
    ark = FakeArk()
    p._ark = ark
    p._ark_video = ark  # same fake serves image + video in the basic tests
    return p


def test_provider_requires_api_key() -> None:
    with pytest.raises(ProviderNotConfiguredError):
        VolcengineProvider(BackendConfig(name="volcengine", type="volcengine"))


def test_split_sync_async_base_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Image (Seedream) and video (Seedance) get separate Ark clients on their
    respective sync/async base URLs (``*_IMAGE_BASE_URL`` / ``*_VIDEO_BASE_URL``,
    the latter carried via ``extra["video_base_url"]`` when it differs)."""
    captured: list[dict[str, Any]] = []

    class CapturingArk:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)
            self.content_generation = SimpleNamespace(tasks=FakeTasks())

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(data=[], usage=None, created_at=0)

    monkeypatch.setattr(volc_mod, "AsyncArk", CapturingArk)
    VolcengineProvider(
        BackendConfig(
            name="volcengine",
            type="volcengine",
            api_key="ark-key",
            base_url="https://image.test",
            extra={"video_base_url": "https://video.test"},
        )
    )
    assert [c["base_url"] for c in captured] == ["https://image.test", "https://video.test"]


def test_single_base_url_when_not_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a separate video base, both clients share the image base."""
    captured: list[dict[str, Any]] = []

    class CapturingArk:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

    monkeypatch.setattr(volc_mod, "AsyncArk", CapturingArk)
    VolcengineProvider(
        BackendConfig(
            name="volcengine", type="volcengine", api_key="ark-key",
            base_url="https://ark.test",
        )
    )
    assert [c["base_url"] for c in captured] == ["https://ark.test", "https://ark.test"]


# -- image --------------------------------------------------------------- #

def test_image_generate_maps_params_and_response(provider: VolcengineProvider) -> None:
    req = UnifiedImageRequest(model="doubao-seedream-4-0-250828", content=[image_text_part("a cat")],
                              size="1024x1024", seed=7, guidance_scale=2.5, watermark=True)
    task = asyncio.run(provider.create_image_task(req))
    assert task.status == "pending" and task.task_id
    # The synthetic task runs the blocking call on first poll.
    task = asyncio.run(provider.get_image_task(task.task_id))
    assert task.status == "succeeded"
    assert task.images[0].url == "https://ark.test/img.png"
    assert task.provider == "volcengine"
    assert task.usage is not None and task.usage.total_tokens == 12
    kw = provider._ark.image_calls[0]
    assert kw["model"] == "doubao-seedream-4-0-250828"
    assert kw["prompt"] == "a cat"
    assert kw["size"] == "1024x1024"
    assert kw["watermark"] is True
    # Seedream 3.0's seed and guidance_scale: no Seedream on Ark takes them now
    assert "seed" not in kw and "guidance_scale" not in kw
    # Only what is set: no null for a field the model does not document
    assert set(kw) == {"model", "prompt", "size", "watermark"}
    assert all(value is not None for value in kw.values())


def test_image_extra_reaches_ark_including_extra_body(provider: VolcengineProvider) -> None:
    # Ark parameters the SDK has no argument for (background, layer_decomposition_options) go in extra_body,
    # which reaches Ark as fields of the body, as the SDK merges it
    req = UnifiedImageRequest(
        model="doubao-seedream-5-5-261028", content=[image_text_part("a sticker of a cat")],
        extra={"output_format": "png", "extra_body": {"background": "transparent"}},
    )
    task = asyncio.run(provider.create_image_task(req))
    asyncio.run(provider.get_image_task(task.task_id))
    kw = provider._ark.image_calls[0]
    assert kw["output_format"] == "png" and kw["background"] == "transparent"
    assert "extra_body" not in kw


def test_image_body_never_carries_nulls_or_request_options(provider: VolcengineProvider) -> None:
    req = UnifiedImageRequest(
        model="doubao-seedream-5.5", content=[image_text_part("a cat"), image_image_part(data="AAAA")],
        size="1280x720", watermark=False,
        extra={"sequential_image_generation": None, "tools": None, "extra_body": {"background": None},
               "extra_headers": {"X-Trace": "1"}, "stream": True},
    )
    task = asyncio.run(provider.create_image_task(req))
    asyncio.run(provider.get_image_task(task.task_id))
    kw = provider._ark.image_calls[0]
    assert kw == {"model": "doubao-seedream-5.5", "prompt": "a cat", "size": "1280x720", "watermark": False,
                  "image": ["data:image/png;base64,AAAA"]}
    assert provider._ark.image_options[0]["headers"] == {"X-Trace": "1"}


def test_image_forwards_url_and_inline_references(provider: VolcengineProvider) -> None:
    """An inline reference must reach the model: dropping it silently draws from the prompt alone."""
    request = UnifiedImageRequest(
        model="doubao-seedream-5.0-pro",
        content=[
            image_text_part("draw it again"),
            image_image_part("https://example.test/one.png"),
            image_image_part(data="AAAA", mime_type="image/jpeg"),
            image_image_part(data="BBBB"),
        ],
    )
    task = asyncio.run(provider.create_image_task(request))
    asyncio.run(provider.get_image_task(task.task_id))
    assert provider._ark.image_calls[-1]["image"] == [
        "https://example.test/one.png",
        "data:image/jpeg;base64,AAAA",
        "data:image/png;base64,BBBB",
    ]


def test_image_propagates_sdk_error(provider: VolcengineProvider) -> None:
    async def boom(*args: Any, **kw: Any) -> Any:
        raise RuntimeError("upstream down")
    provider._ark.post = boom
    task = asyncio.run(provider.create_image_task(UnifiedImageRequest(model="m", content=[image_text_part("x")])))
    with pytest.raises(ProviderRequestError):
        asyncio.run(provider.get_image_task(task.task_id))


# -- video create -------------------------------------------------------- #

def test_video_create_t2v_content(provider: VolcengineProvider) -> None:
    req = UnifiedVideoRequest(
        model="doubao-seedance-2-0-260128", content=[text_part("a cat playing")],
        duration=11, ratio="16:9", generate_audio=True, watermark=True,
    )
    task = asyncio.run(provider.create_video_task(req))
    assert task.task_id == "ark-task-1" and task.status == "pending"
    kw = provider._ark.content_generation.tasks.create_calls[0]
    assert kw["model"] == "doubao-seedance-2-0-260128"
    assert kw["content"] == [{"type": "text", "text": "a cat playing"}]
    assert kw["duration"] == 11 and kw["ratio"] == "16:9"
    assert kw["generate_audio"] is True and kw["watermark"] is True


def test_video_create_i2v_first_and_last_frame(provider: VolcengineProvider) -> None:
    req = UnifiedVideoRequest(
        model="doubao-seedance-2-0-260128",
        content=[
            text_part("animate"),
            image_part("https://x.test/first.png", "first_frame"),
            image_part("https://x.test/last.png", "last_frame"),
        ],
    )
    asyncio.run(provider.create_video_task(req))
    content = provider._ark.content_generation.tasks.create_calls[0]["content"]
    types = [c["type"] for c in content]
    assert types == ["text", "image_url", "image_url"]
    assert content[1]["role"] == "first_frame" and content[1]["image_url"]["url"] == "https://x.test/first.png"
    assert content[2]["role"] == "last_frame" and content[2]["image_url"]["url"] == "https://x.test/last.png"


def test_video_create_reference_images_videos_audios(provider: VolcengineProvider) -> None:
    req = UnifiedVideoRequest(
        model="doubao-seedance-2-0-260128",
        content=[
            text_part("follow the ref"),
            image_part("https://x.test/r1.png", "reference_image"),
            image_part("https://x.test/r2.png", "reference_image"),
            video_part("https://x.test/rv.mp4"),
            audio_part("https://x.test/ra.mp3"),
        ],
    )
    asyncio.run(provider.create_video_task(req))
    content = provider._ark.content_generation.tasks.create_calls[0]["content"]
    roles = [(c["type"], c.get("role")) for c in content]
    assert ("image_url", "reference_image") in roles
    assert ("video_url", "reference_video") in roles
    assert ("audio_url", "reference_audio") in roles
    assert sum(1 for t, _ in roles if t == "image_url" and _ == "reference_image") == 2


def test_video_create_passes_seedance_knobs(provider: VolcengineProvider) -> None:
    req = UnifiedVideoRequest(
        model="doubao-seedance-2-0-260128", content=[text_part("x")],
        width=1920, height=1080, callback_url="https://x.test/cb", return_last_frame=True,
        extra={"service_tier": "default", "priority": 5},
    )
    asyncio.run(provider.create_video_task(req))
    kw = provider._ark.content_generation.tasks.create_calls[0]
    assert kw["resolution"] == "1080p" and kw["ratio"] == "16:9"
    assert kw["callback_url"] == "https://x.test/cb"
    assert kw["return_last_frame"] is True and kw["service_tier"] == "default" and kw["priority"] == 5


def test_seed_camera_and_frames_reach_seedance_1_only(provider: VolcengineProvider) -> None:
    # ModelArk lists only Seedance 1.0 pro (/ pro fast) for seed, camera_fixed and frames
    calls = provider._ark.content_generation.tasks.create_calls
    for model in ("doubao-seedance-1-0-pro-250528", "doubao-seedance-2-0-260128", "doubao-seedance-2-5-flash-261115"):
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(
            model=model, content=[text_part("x")], seed=42, camera_fixed=True, frame_count=121)))
    v1, v2, v25 = calls
    assert v1["seed"] == 42 and v1["camera_fixed"] is True and v1["frames"] == 121
    for kw in (v2, v25):
        assert not {"seed", "camera_fixed", "frames"} & set(kw)


@pytest.mark.parametrize(("width", "height", "tier"), [
    (854, 480, "480p"), (640, 640, "480p"), (992, 432, "480p"),
    (1280, 720, "720p"), (960, 960, "720p"), (1112, 834, "720p"), (1470, 630, "720p"),
    (1920, 1080, "1080p"), (1440, 1440, "1080p"), (1664, 1248, "1080p"),
    (3840, 2160, "4k"), (2880, 2880, "4k"), (4398, 1886, "4k"),
])
def test_seedance_resolution_follows_the_pixel_tables(provider: VolcengineProvider, width: int, height: int,
                                                       tier: str) -> None:
    # Every ratio of a tier has about the same area; the short side alone would say 960x960 is 1080p
    asyncio.run(provider.create_video_task(UnifiedVideoRequest(
        model="doubao-seedance-2-0-260128", content=[text_part("x")], width=width, height=height)))
    assert provider._ark.content_generation.tasks.create_calls[0]["resolution"] == tier


def test_seedance_resolution_names_4k_as_ark_does(provider: VolcengineProvider) -> None:
    calls = provider._ark.content_generation.tasks.create_calls
    for value in ("4K", "2160p", "720P"):
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(
            model="doubao-seedance-2-5-260628", content=[text_part("x")], resolution=value)))
    assert [c["resolution"] for c in calls] == ["4k", "4k", "720p"]


def test_seedance25_frames_keep_the_first_frames_ratio(provider: VolcengineProvider) -> None:
    # Seedance 2.5 takes only ratio adaptive with a first frame; 2.0 may set one, and 2.5 text-to-video too
    calls = provider._ark.content_generation.tasks.create_calls
    frame = image_part("https://x.test/first.png", "first_frame")
    for model, parts in (("doubao-seedance-2-5-flash-261115", [frame]), ("doubao-seedance-2-5-260628", [frame]),
                         ("doubao-seedance-2-0-260128", [frame]), ("doubao-seedance-2-5-260628", [])):
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(
            model=model, content=[text_part("x"), *parts], ratio="16:9")))
    assert [c.get("ratio") for c in calls] == [None, None, "16:9", "16:9"]


def test_video_create_propagates_sdk_error(provider: VolcengineProvider) -> None:
    async def boom(**kw: Any) -> Any:
        raise RuntimeError("ark 500")
    provider._ark.content_generation.tasks.create = boom
    with pytest.raises(ProviderRequestError):
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(model="m", content=[text_part("x")])))


# -- video poll ---------------------------------------------------------- #

def _task(status: str, **extra: Any) -> Any:
    return SimpleNamespace(
        id="ark-task-1", model="doubao-seedance-2-0-260128", status=status,
        content=extra.get("content"),
        usage=extra.get("usage"),
        error=extra.get("error"),
        created_at=1700000000, updated_at=1700000060,
    )


def test_poll_running_then_succeeded(provider: VolcengineProvider) -> None:
    tasks = provider._ark.content_generation.tasks
    tasks.queue(_task("running"))
    tasks.queue(_task("succeeded", content=SimpleNamespace(video_url="https://x.test/v.mp4", last_frame_url="https://x.test/lf.png"),
                       usage=SimpleNamespace(completion_tokens=100, total_tokens=120)))
    t1 = asyncio.run(provider.get_video_task("ark-task-1"))
    assert t1.status == "running" and not t1.video_urls
    t2 = asyncio.run(provider.get_video_task("ark-task-1"))
    assert t2.status == "succeeded"
    assert t2.video_urls == ["https://x.test/v.mp4"]
    assert t2.cover_url == "https://x.test/lf.png"
    assert t2.usage is not None and t2.usage.extra["total_tokens"] == 120


def test_poll_queued_is_pending(provider: VolcengineProvider) -> None:
    provider._ark.content_generation.tasks.queue(_task("queued"))
    t = asyncio.run(provider.get_video_task("ark-task-1"))
    assert t.status == "pending"


def test_poll_failed_carries_error(provider: VolcengineProvider) -> None:
    provider._ark.content_generation.tasks.queue(
        _task("failed", error=SimpleNamespace(code="RATE_LIMIT", message="too fast")))
    t = asyncio.run(provider.get_video_task("ark-task-1"))
    assert t.status == "failed"
    assert "RATE_LIMIT" in (t.error or "") and "too fast" in (t.error or "")


def test_poll_cancelled(provider: VolcengineProvider) -> None:
    provider._ark.content_generation.tasks.queue(_task("cancelled"))
    t = asyncio.run(provider.get_video_task("ark-task-1"))
    assert t.status == "cancelled"


def test_poll_propagates_sdk_error(provider: VolcengineProvider) -> None:
    async def boom(*, task_id: str) -> Any:
        raise RuntimeError("ark 404")
    provider._ark.content_generation.tasks.get = boom
    with pytest.raises(ProviderRequestError):
        asyncio.run(provider.get_video_task("nope"))


def test_seedance2_keeps_frames_and_drops_references(provider: VolcengineProvider) -> None:
    # First frame, first+last frame and multimodal references are exclusive Seedance 2.x modes.
    req = UnifiedVideoRequest(
        model="doubao-seedance-2-5-260628",
        content=[
            text_part("animate"),
            image_part("https://x.test/first.png", "first_frame"),
            image_part("https://x.test/r1.png", "reference_image"),
            video_part("https://x.test/rv.mp4"),
            audio_part("https://x.test/ra.mp3"),
        ],
    )
    asyncio.run(provider.create_video_task(req))
    content = provider._ark.content_generation.tasks.create_calls[0]["content"]
    assert [(c["type"], c.get("role")) for c in content] == [("text", None), ("image_url", "first_frame")]


def test_seedance1_content_passes_through_unchanged(provider: VolcengineProvider) -> None:
    req = UnifiedVideoRequest(
        model="doubao-seedance-1-0-pro-250528",
        content=[text_part("animate"), image_part("https://x.test/first.png", "first_frame"),
                 image_part("https://x.test/r1.png", "reference_image")],
    )
    asyncio.run(provider.create_video_task(req))
    assert len(provider._ark.content_generation.tasks.create_calls[0]["content"]) == 3
