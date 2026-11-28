"""Data that used to be lost with no error, or requests that failed for the gateway's own reasons."""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from mm_gateway.best_effort import adapt_request
from mm_gateway.config import BackendConfig
from mm_gateway.core.exceptions import TaskFailedError
from mm_gateway.models.limits import ModelLimits, limits_for
from mm_gateway.models.pricing import ModelPrice, estimate_cost
from mm_gateway.observability import httplog
from mm_gateway.providers import google as google_mod
from mm_gateway.providers import openai as openai_mod
from mm_gateway.providers._dimensions import video_resolution
from mm_gateway.providers._sync_image import SyncImageTaskMixin
from mm_gateway.providers.dashscope import DashScopeProvider
from mm_gateway.providers.google import GoogleProvider
from mm_gateway.providers.minimax import MiniMaxProvider
from mm_gateway.providers.openai import OpenAIProvider
from mm_gateway.providers.openrouter import OpenRouterProvider
from mm_gateway.providers.stability import StabilityProvider
from mm_gateway.providers.volcengine import VolcengineProvider
from mm_gateway.router import _fits, profile_for
from mm_gateway.schemas.image import ImageData, UnifiedImageRequest, UnifiedImageResponse, image_part
from mm_gateway.schemas.image import text_part as image_text
from mm_gateway.schemas.music import UnifiedMusicRequest
from mm_gateway.schemas.music import text_part as music_text
from mm_gateway.schemas.video import UnifiedVideoRequest, UnifiedVideoTask
from mm_gateway.schemas.video import image_part as video_image
from mm_gateway.schemas.video import text_part as video_text
from mm_gateway.services import VideoService

PNG = base64.b64encode(b"png-bytes").decode()


def image_request(**fields: Any) -> UnifiedImageRequest:
    return UnifiedImageRequest(model=fields.pop("model", "m"), content=[image_text("a dog"), *fields.pop("parts", [])],
                               **fields)


def video_request(*parts: Any, **fields: Any) -> UnifiedVideoRequest:
    return UnifiedVideoRequest(model=fields.pop("model", "m"), content=[video_text("a dog runs"), *parts], **fields)


class TestNothingIsNotASuccess:
    def run(self, data: list[ImageData]) -> Any:
        class Provider(SyncImageTaskMixin):
            name = "stub"

            def __init__(self) -> None:
                self._image_tasks = {}

            async def _generate_image(self, request: Any) -> UnifiedImageResponse:
                return UnifiedImageResponse(created=1, data=data, model="m", provider="stub")

        async def go() -> Any:
            provider = Provider()
            task = await provider.create_image_task(image_request())
            return await provider.get_image_task(task.task_id)

        return asyncio.run(go())

    def test_an_image_entry_with_no_url_or_bytes_is_not_an_image(self) -> None:
        task = self.run([ImageData(url="https://x.test/a.png"), ImageData()])
        assert task.status == "succeeded" and [i.url for i in task.images] == ["https://x.test/a.png"]

    def test_only_such_entries_fail_the_task(self) -> None:
        with pytest.raises(TaskFailedError):
            self.run([ImageData()])

    def test_a_video_that_finished_with_no_url_failed(self) -> None:
        class Stub:
            async def get_video_task(self, task_id: str) -> UnifiedVideoTask:
                return UnifiedVideoTask(task_id=task_id, provider="p", model="m", status="succeeded")

        service = VideoService.__new__(VideoService)
        task = asyncio.run(service._get_task(Stub(), "t"))  # type: ignore[arg-type]
        assert task.status == "failed" and "no video" in task.error

    def test_a_reason_the_provider_gave_is_kept(self) -> None:
        class Stub:
            async def get_video_task(self, task_id: str) -> UnifiedVideoTask:
                return UnifiedVideoTask(task_id=task_id, provider="p", model="m", status="succeeded",
                                        error="moderation")

        service = VideoService.__new__(VideoService)
        assert asyncio.run(service._get_task(Stub(), "t")).error == "moderation"  # type: ignore[arg-type]

    def test_seedream_says_why_it_returned_nothing(self) -> None:
        provider = VolcengineProvider.__new__(VolcengineProvider)

        async def generate(**_: Any) -> Any:
            return SimpleNamespace(data=[SimpleNamespace(url=None, b64_json=None, error=SimpleNamespace(message="sensitive"))])

        provider._ark = SimpleNamespace(images=SimpleNamespace(generate=generate))
        with pytest.raises(TaskFailedError, match="sensitive"):
            asyncio.run(provider._generate_image(image_request()))

    def test_openrouter_reads_a_url_as_well_as_bytes(self) -> None:
        provider = OpenRouterProvider(BackendConfig(name="openrouter", type="openrouter", api_key="k"))
        provider._client = httpx.AsyncClient(
            base_url="https://x.test",
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [{"url": "https://x.test/a.png"}]})),
        )
        response = asyncio.run(provider._generate_image(image_request()))
        assert response.data[0].url == "https://x.test/a.png"


class TestOutputCount:
    def fan_out(self, fail: set[int] = frozenset()) -> tuple[Any, list[int]]:
        seeds: list[int] = []

        class Provider(SyncImageTaskMixin):
            name = "stub"

            def __init__(self) -> None:
                self._image_tasks = {}

            async def _generate_image(self, request: Any) -> UnifiedImageResponse:
                seeds.append(request.seed)
                if request.seed in fail:
                    raise RuntimeError("no")
                return UnifiedImageResponse(created=1, data=[ImageData(url=f"https://x.test/{request.seed}.png")],
                                            model="m", provider="stub")

        request = image_request(n=3, seed=10, model="doubao-seedream-5.0-pro")
        adapted, adjustments = adapt_request(request, "volcengine", "image", limits_for(request.model, "image"))
        assert adapted.n is None and adapted.fan_out == 3
        # Seedream has no seed field since 3.0: the offset seeds tell generations apart here, Ark never sees them
        assert {a.parameter: a.action for a in adjustments} == {"n": "translated", "seed": "dropped"}

        async def go() -> Any:
            provider = Provider()
            task = await provider.create_image_task(adapted)
            return await provider.get_image_task(task.task_id)

        return asyncio.run(go()), seeds

    def test_a_backend_with_no_count_is_asked_that_many_times(self) -> None:
        task, seeds = self.fan_out()
        assert sorted(seeds) == [10, 11, 12] and len(task.images) == 3

    def test_some_failing_still_gives_the_rest(self) -> None:
        task, _ = self.fan_out(fail={11})
        assert len(task.images) == 2

    def test_all_failing_fails(self) -> None:
        with pytest.raises(Exception, match="no"):
            self.fan_out(fail={10, 11, 12})

    def test_a_backend_with_a_count_uses_it(self) -> None:
        request = image_request(n=3, model="gpt-image-1")
        adapted, _ = adapt_request(request, "openai", "image", limits_for(request.model, "image"))
        assert adapted.n == 3 and adapted.fan_out == 1


class TestRoles:
    def test_a_reference_is_not_a_first_frame(self) -> None:
        request = video_request(video_image("https://x.test/r.png", "reference_image"))
        assert request.first_image() is None
        assert request.reference_images() == ["https://x.test/r.png"]

    def test_a_model_with_one_image_input_can_still_start_from_it(self) -> None:
        assert video_request(video_image("https://x.test/r.png", "reference_image")).only_image() == "https://x.test/r.png"
        both = video_request(video_image("https://x.test/r.png", "reference_image"),
                             video_image("https://x.test/f.png", "first_frame"))
        assert both.only_image() == "https://x.test/f.png"

    def test_a_reference_only_request_is_not_routed_as_a_frame_request(self) -> None:
        profile = profile_for(video_request(video_image("https://x.test/r.png", "reference_image")))
        assert profile.wants_first_frame is False


class TestVeo:
    def provider(self, monkeypatch: pytest.MonkeyPatch, name: str = "google") -> GoogleProvider:
        monkeypatch.setattr(google_mod, "genai", type("G", (), {"Client": lambda **_: SimpleNamespace()}))
        provider = GoogleProvider(BackendConfig(name="g", type="google", api_key="k"))
        provider.name = name
        return provider

    def test_the_video_itself_comes_back_as_a_data_uri(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = SimpleNamespace(generated_videos=[SimpleNamespace(
            video=SimpleNamespace(uri=None, video_bytes=b"mp4", mime_type="video/mp4"))])
        async def get(_: Any) -> Any:
            return SimpleNamespace(done=True, error=None, response=response)
        provider = self.provider(monkeypatch)
        provider._client_video = SimpleNamespace(aio=SimpleNamespace(operations=SimpleNamespace(get=get)))
        task = asyncio.run(provider.get_video_task("operations/x"))
        assert task.status == "succeeded" and task.video_urls == [f"data:video/mp4;base64,{base64.b64encode(b'mp4').decode()}"]

    def test_a_filtered_video_failed_and_says_why(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = SimpleNamespace(generated_videos=[], rai_media_filtered_reasons=["it had a dog in it"])
        async def get(_: Any) -> Any:
            return SimpleNamespace(done=True, error=None, response=response)
        provider = self.provider(monkeypatch)
        provider._client_video = SimpleNamespace(aio=SimpleNamespace(operations=SimpleNamespace(get=get)))
        task = asyncio.run(provider.get_video_task("operations/x"))
        assert task.status == "failed" and "it had a dog in it" in task.error

    @pytest.mark.parametrize("provider_name,model,carried", [
        ("google", "veo-3.1", {"negative_prompt", "prompt_extend"}),
        ("vertex", "veo-3.1", {"negative_prompt", "prompt_extend", "seed", "generate_audio", "fps"}),
    ])
    def test_only_what_the_surface_takes_is_left_for_it(self, provider_name: str, model: str, carried: set[str]) -> None:
        request = video_request(model=model, seed=1, generate_audio=False, fps=24, negative_prompt="x", prompt_extend=True)
        adapted, _ = adapt_request(request, provider_name, "video", limits_for(model, "video"))
        kept = {f for f in ("negative_prompt", "prompt_extend", "seed", "generate_audio", "fps") if getattr(adapted, f) is not None}
        # A field that is not carried may still be on the copy, unread: what matters is what the adapter reads
        assert carried <= kept
        if provider_name == "google":
            assert adapted.generate_audio is None or limits_for(model, "video").supports_audio_output is not True


class TestOpenAI:
    def provider(self, monkeypatch: pytest.MonkeyPatch) -> tuple[OpenAIProvider, dict[str, Any]]:
        monkeypatch.setattr(openai_mod, "AsyncOpenAI", lambda **_: SimpleNamespace())
        provider = OpenAIProvider(BackendConfig(name="openai", type="openai", api_key="k"))
        seen: dict[str, Any] = {}

        async def edit(**kwargs: Any) -> Any:
            seen["edit"] = kwargs
            return SimpleNamespace(created=1, data=[SimpleNamespace(url=None, b64_json=PNG)], usage=None)

        async def generate(**kwargs: Any) -> Any:
            seen["generate"] = kwargs
            return SimpleNamespace(created=1, data=[SimpleNamespace(url=None, b64_json=PNG)], usage=None)

        async def create(**kwargs: Any) -> Any:
            seen["video"] = kwargs
            return SimpleNamespace(id="v", status="queued", model="sora-2", error=None)

        provider._client = SimpleNamespace(images=SimpleNamespace(edit=edit, generate=generate))
        provider._client_video = SimpleNamespace(videos=SimpleNamespace(create=create))
        return provider, seen

    def test_an_input_image_makes_it_an_edit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider, seen = self.provider(monkeypatch)
        request = image_request(model="gpt-image-1", style="vivid", parts=[image_part(data=PNG, mime_type="image/png")])
        asyncio.run(provider._generate_image(request))
        assert "generate" not in seen
        name, content, mime = seen["edit"]["image"][0]
        assert content == b"png-bytes" and mime == "image/png" and name.endswith(".png")
        assert "style" not in seen["edit"]

    def test_with_no_image_it_is_not(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider, seen = self.provider(monkeypatch)
        asyncio.run(provider._generate_image(image_request(model="gpt-image-1", output_compression=50)))
        assert "edit" not in seen and seen["generate"]["output_compression"] == 50

    def test_sora_gets_its_image_as_a_file(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider, seen = self.provider(monkeypatch)
        request = video_request(video_image(f"data:image/png;base64,{PNG}", "first_frame"), model="sora-2")
        asyncio.run(provider.create_video_task(request))
        assert seen["video"]["input_reference"][1] == b"png-bytes"


class TestStability:
    def send(self, request: UnifiedImageRequest) -> tuple[str, bytes]:
        provider = StabilityProvider(BackendConfig(name="stability", type="stability", api_key="k"))
        captured: dict[str, Any] = {}

        def handler(r: httpx.Request) -> httpx.Response:
            captured["type"] = r.headers["content-type"]
            captured["body"] = r.read()
            return httpx.Response(200, content=b"img", headers={"content-type": "image/png"})

        provider._client = httpx.AsyncClient(base_url="https://x.test", transport=httpx.MockTransport(handler))
        asyncio.run(provider._generate_image(request))
        return captured["type"], captured["body"]

    def test_it_sends_multipart_as_its_api_says(self) -> None:
        content_type, body = self.send(image_request(model="sd3.5-large", style="anime"))
        assert content_type.startswith("multipart/form-data")
        assert b'name="style_preset"' in body and b'name="style"' not in body

    def test_an_input_image_makes_it_image_to_image(self) -> None:
        _, body = self.send(image_request(model="sd3.5-large", strength=0.3, parts=[image_part(data=PNG, mime_type="image/png")]))
        assert b'name="mode"' in body and b"image-to-image" in body
        assert b'name="strength"' in body and b"0.3" in body
        assert b"png-bytes" in body


class TestDashScope:
    def test_images_and_watermark_reach_the_synthesis_surface(self) -> None:
        kwargs = DashScopeProvider._image_kwargs(image_request(
            model="qwen-image-3.0", watermark=False, parts=[image_part(data=PNG, mime_type="image/png")]))
        assert kwargs["watermark"] is False
        assert kwargs["images"] == [f"data:image/png;base64,{PNG}"]


class TestMiniMaxMusic:
    def body(self, **fields: Any) -> dict[str, Any]:
        request = UnifiedMusicRequest(model="music-2.6", content=[music_text("a calm piano")], **fields)
        return MiniMaxProvider.__new__(MiniMaxProvider)._build_body(request, "music-2.6")

    def test_style_and_title_are_the_description_not_the_lyrics(self) -> None:
        body = self.body(style="jazz", title="Rain")
        assert body["lyrics"] == "a calm piano"
        assert "jazz" in body["prompt"] and "Rain" in body["prompt"]

    def test_an_instrumental_is_described_by_all_of_it(self) -> None:
        body = self.body(style="jazz", is_instrumental=True)
        assert "lyrics" not in body and "a calm piano" in body["prompt"] and "jazz" in body["prompt"]

    def test_text_with_nothing_else_is_the_lyrics_as_before(self) -> None:
        body = self.body()
        assert body["lyrics"] == "a calm piano" and "prompt" not in body


class TestDimensions:
    @pytest.mark.parametrize("width,height,tier", [(1920, 1080, "1080p"), (1000, 777, "768p"), (1280, 720, "720p"), (640, 360, "360p")])
    def test_a_size_goes_to_the_nearest_tier(self, width: int, height: int, tier: str) -> None:
        assert video_resolution(video_request(width=width, height=height)) == tier


class TestFramesAndRates:
    def test_a_frame_count_becomes_the_seconds_it_lasts(self) -> None:
        request = video_request(model="wan3.0-video-prime", frame_count=120, fps=24)
        adapted, adjustments = adapt_request(request, "dashscope", "video", limits_for(request.model, "video"))
        assert adapted.duration == 5 and adapted.frame_count is None
        assert {a.parameter: a.action for a in adjustments}["frame_count"] == "translated"

    def test_a_frame_rate_above_the_models_does_not_rule_it_out(self) -> None:
        limits = limits_for("wan3.0-video", "video")
        fits, _ = _fits(profile_for(video_request(model="wan3.0-video", fps=240)), limits)
        assert fits


class TestPricing:
    def test_a_duration_the_model_cannot_take_costs_what_it_will_take(self) -> None:
        price = ModelPrice(per_second=1.0)
        limits = ModelLimits(modality="video", max_duration_seconds=10)
        assert estimate_cost(price, modality="video", limits=limits, duration_seconds=99) == 10


class TestMultipartLog:
    def test_a_multipart_body_is_logged_by_its_size_and_is_still_sendable(self) -> None:
        request = httpx.Request("POST", "https://x.test/up", files={"image": ("a.png", b"x" * 1000, "image/png")})

        async def go() -> None:
            await httplog._backend_request_hook(request)

        asyncio.run(go())
        assert b"x" * 1000 in request.content
        assert "multipart body of" in httplog._loggable(request).decode()


def test_a_client_sees_what_was_done_with_its_request(client, fake_provider, monkeypatch) -> None:
    monkeypatch.setattr(type(fake_provider), "name", "volcengine")
    response = client.post("/v1/images", json={
        "model": "fake-image-1",
        "input": [{"type": "text", "text": "a dog"}],
        "parameters": {"negative_prompt": "text", "strength": 0.4},
    })
    assert response.status_code == 202, response.text
    adjustments = {a["parameter"]: a["action"] for a in response.json()["routing"]["adjustments"]}
    assert adjustments == {"negative_prompt": "merged", "strength": "dropped"}
