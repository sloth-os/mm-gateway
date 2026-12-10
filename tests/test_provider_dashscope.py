"""Tests for the DashScope provider (Wanx/Qwen-Image image + Wan video).

The provider talks to the async AIO SDK classes (``AioImageSynthesis`` /
``AioImageGeneration`` / ``AioVideoSynthesis``); we swap fakes onto the module
so no network is made. Responses are read via attribute access, so plain
``SimpleNamespace`` objects stand in for the SDK's DictMixin models.

DashScope serves two image surfaces, and the adapter routes by model family:

* **Wan2.x-image generation** (``wan2.7-image`` / ``wan2.6-image``) lives on the
  **multimodal-generation** surface (``AioImageGeneration``) — a messages-shaped
  body, with finished images in ``output.choices[].message.content[]``.
* **Wanx2.1 / Qwen-Image synthesis** (``wanx2.1-t2i-*``, ``qwen-image-2.0-pro``)
  stays on the **image-synthesis** surface (``AioImageSynthesis``) — a
  prompt-shaped body, with finished images in ``output.results[].url``.

Both surfaces try the **native async task path** by default (``async_call``
submits a real task id, ``wait`` blocks until SUCCEEDED) — the unrestricted
route that serves every model including ``qwen-image-2.0-pro``. When the
backend rejects async submission (403 / "does not support asynchronous calls")
the adapter falls back to the synchronous inline path (``sync_call`` on the
synthesis surface, ``call`` on the generation surface — both headerless). When
the front end asks to block (``sync=True`` from ``wait=true`` or the
``image_sync_default`` setting) the adapter uses the synchronous inline path
*directly*, skipping async submit/wait — important on third-party
DashScope-compatible gateways whose async task poll endpoint is broken. Both
are wrapped as a synthetic in-memory task by ``SyncImageTaskMixin``:
``create_image_task`` mints a gateway-local ``img-`` id and returns
``pending``; the first ``get_image_task`` poll runs the blocking generation and
moves the task to ``succeeded``/``failed``. Video stays on the native
``async_call`` / ``fetch`` flow, which is unaffected.

Regression note: ``_generate_image`` must not touch ``request.prompt_extend`` —
``UnifiedImageRequest`` has no such field, and the old code raised
``AttributeError`` on every image call.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from mm_gateway.config import BackendConfig
from mm_gateway.core.exceptions import (
    ProviderNotConfiguredError,
    ProviderRequestError,
    TaskFailedError,
)
from mm_gateway.providers import dashscope as dashscope_mod
from mm_gateway.providers.dashscope import DashScopeProvider
from mm_gateway.schemas.image import UnifiedImageRequest
from mm_gateway.schemas.image import image_part as image_image_part
from mm_gateway.schemas.image import text_part as image_text_part
from mm_gateway.schemas.video import UnifiedVideoRequest, audio_part, image_part, text_part, video_part


def _succeeded(url: str = "https://dashscope.test/img.png") -> Any:
    return SimpleNamespace(
        status_code=200,
        code=None,
        message=None,
        output=SimpleNamespace(
            task_status="SUCCEEDED",
            results=[SimpleNamespace(url=url)],
        ),
    )


class FakeImageSynthesis:
    """Fake for the image path. Native async (``async_call``+``wait``) is the
    default; ``sync_call`` is the fallback used when async is rejected.

    ``reject_async`` makes ``async_call`` return a 403 AccessDenied body (the
    shape third-party gateways / keys-without-async-entitlement return), so the
    adapter falls back to ``sync_call``. ``raise_async`` makes ``async_call``
    raise instead (some SDK builds raise rather than returning an error body).
    """

    def __init__(self) -> None:
        self.async_kwargs: dict[str, Any] | None = None
        self.sync_kwargs: dict[str, Any] | None = None
        self.wait_kwargs: dict[str, Any] | None = None
        self.async_calls: int = 0
        self.sync_calls: int = 0
        self.wait_calls: list[str] = []
        self.reject_async: bool = False
        self.raise_async: str | None = None
        self._wait_result: Any = _succeeded()

    async def async_call(self, **kwargs: Any) -> Any:
        self.async_kwargs = kwargs
        self.async_calls += 1
        if self.raise_async is not None:
            raise RuntimeError(self.raise_async)
        if self.reject_async:
            return SimpleNamespace(
                status_code=403,
                code="AccessDenied",
                message="current user api does not support asynchronous calls",
                output=None,
            )
        return SimpleNamespace(
            status_code=200, output=SimpleNamespace(task_id="ds-task-1")
        )

    async def wait(self, task_id: str, **kwargs: Any) -> Any:
        self.wait_kwargs = kwargs
        self.wait_calls.append(task_id)
        return self._wait_result

    async def sync_call(self, **kwargs: Any) -> Any:
        self.sync_kwargs = kwargs
        self.sync_calls += 1
        return self._wait_result


def _generation_succeeded(url: str = "https://dashscope.test/gen.png") -> Any:
    """A successful multimodal-generation response — image in choices[].content."""
    return SimpleNamespace(
        status_code=200,
        code=None,
        message=None,
        output=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=[{"image": url}],
                    ),
                ),
            ],
        ),
    )


class FakeImageGeneration:
    """Fake for the multimodal-generation surface (``AioImageGeneration``).

    Mirrors ``FakeImageSynthesis`` but on the messages-shaped surface:
    ``async_call``+``wait`` is the native path, ``call`` is the sync fallback,
    and the finished image rides ``output.choices[].message.content[]`` as a
    ``{"image": url}`` item (matching the SDK's ``ImageGenerationResponse``).
    """

    def __init__(self) -> None:
        self.async_kwargs: dict[str, Any] | None = None
        self.sync_kwargs: dict[str, Any] | None = None
        self.wait_kwargs: dict[str, Any] | None = None
        self.async_calls: int = 0
        self.sync_calls: int = 0
        self.wait_calls: list[str] = []
        self.reject_async: bool = False
        self.raise_async: str | None = None
        self._wait_result: Any = _generation_succeeded()

    async def async_call(self, **kwargs: Any) -> Any:
        self.async_kwargs = kwargs
        self.async_calls += 1
        if self.raise_async is not None:
            raise RuntimeError(self.raise_async)
        if self.reject_async:
            return SimpleNamespace(
                status_code=403,
                code="AccessDenied",
                message="current user api does not support asynchronous calls",
                output=None,
            )
        return SimpleNamespace(
            status_code=200, output=SimpleNamespace(task_id="gen-task-1")
        )

    async def wait(self, task_id: str, **kwargs: Any) -> Any:
        self.wait_kwargs = kwargs
        self.wait_calls.append(task_id)
        return self._wait_result

    async def call(self, **kwargs: Any) -> Any:
        self.sync_kwargs = kwargs
        self.sync_calls += 1
        return self._wait_result


class FakeVideoSynthesis:
    def __init__(self) -> None:
        self.call_kwargs: dict[str, Any] | None = None
        self.fetch_calls: list[str] = []
        self._next: list[Any] = []

    async def async_call(self, **kwargs: Any) -> Any:
        self.call_kwargs = kwargs
        return SimpleNamespace(output=SimpleNamespace(task_id="vid-task-1"))

    async def fetch(self, task_id: str, **kwargs: Any) -> Any:
        self.fetch_kwargs = kwargs
        self.fetch_calls.append(task_id)
        if self._next:
            return self._next.pop(0)
        return SimpleNamespace(
            output=SimpleNamespace(task_status="RUNNING", model="wanx2.1-t2v-turbo")
        )

    def queue(self, result: Any) -> None:
        self._next.append(result)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> DashScopeProvider:
    img = FakeImageSynthesis()
    gen = FakeImageGeneration()
    vid = FakeVideoSynthesis()
    monkeypatch.setattr(dashscope_mod, "AioImageSynthesis", img)
    monkeypatch.setattr(dashscope_mod, "AioImageGeneration", gen)
    monkeypatch.setattr(dashscope_mod, "AioVideoSynthesis", vid)
    p = DashScopeProvider(
        BackendConfig(name="dashscope", type="dashscope", api_key="ds-key")
    )
    p._fake_image = img  # type: ignore[attr-defined]
    p._fake_image_gen = gen  # type: ignore[attr-defined]
    p._fake_video = vid  # type: ignore[attr-defined]
    return p


def _mount_video(provider: DashScopeProvider, handler) -> list[str]:
    """Replace the provider's video-poll httpx client with a ``MockTransport``
    driven by ``handler``; return the list of polled URLs (captured in order).

    The video *poll* is hand-rolled over httpx (see ``get_video_task``): it no
    longer goes through the SDK's ``AioVideoSynthesis.fetch``, so video-poll
    tests script the response here rather than queueing ``_fake_video`` results.
    The client carries no base_url — the adapter builds the full slashless URL.
    """
    captured: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(str(request.url))
        return handler(request)

    provider._client_video = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    return captured


def _synthesis_succeeded(url: str = "https://dashscope.test/img.png") -> dict:
    """A SUCCEEDED image-synthesis poll body — images in ``output.results[].url``."""
    return {
        "output": {
            "task_status": "SUCCEEDED",
            "results": [{"url": url}],
        }
    }


def _generation_succeeded_body(url: str = "https://dashscope.test/gen.png") -> dict:
    """A SUCCEEDED multimodal-generation poll body — image in
    ``output.choices[].message.content[]``.

    The message carries ``role`` (as the real DashScope task-poll envelope does);
    ``ImageGenerationResponse.from_api_response`` materializes ``Choice →
    Message(**message)`` and ``Message.__init__`` requires ``role``, so omitting
    it would crash the poll with a spurious ``Message.__init__`` TypeError.
    """
    return {
        "output": {
            "task_status": "SUCCEEDED",
            "choices": [{"message": {"role": "assistant", "content": [{"image": url}]}}],
        }
    }


def _mount_image(provider: DashScopeProvider, handler) -> list[str]:
    """Replace the provider's image-poll httpx client with a ``MockTransport``
    driven by ``handler``; return the list of polled URLs (captured in order).

    The image *poll* is hand-rolled over httpx (see ``_poll_task``): it no
    longer goes through the SDK's ``AioImageSynthesis.wait`` /
    ``AioImageGeneration.wait``, so image-poll tests script the response here
    rather than setting ``_wait_result`` on the fakes. The client carries no
    base_url — the adapter builds the full slashless URL.
    """
    captured: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(str(request.url))
        return handler(request)

    provider._client_image = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    return captured


def _mount_image_succeeded(provider: DashScopeProvider, *, generation: bool = False) -> list[str]:
    """Convenience: mount a SUCCEEDED image poll (synthesis by default, or the
    generation surface) and return the captured poll URLs."""
    body = _generation_succeeded_body() if generation else _synthesis_succeeded()
    return _mount_image(provider, lambda req: httpx.Response(200, json=body))


def test_provider_requires_api_key() -> None:
    with pytest.raises(ProviderNotConfiguredError):
        DashScopeProvider(BackendConfig(name="dashscope", type="dashscope"))


def test_image_generate_native_async_path(provider: DashScopeProvider) -> None:
    """Default path: native async_call + wait, no sync_call fallback."""
    req = UnifiedImageRequest(
        model="wanx2.1-t2i-turbo",
        content=[image_text_part("a cat")],
        width=1024,
        height=1024,
        seed=7,
        n=1,
        negative_prompt="blurry",
    )
    # create_image_task mints a gateway-local id and returns pending; it does
    # NOT call the SDK yet — the generation runs on first poll.
    task = asyncio.run(provider.create_image_task(req))
    assert task.status == "pending" and task.task_id.startswith("img-")
    assert provider._fake_image.async_calls == 0  # type: ignore[attr-defined]
    # The first poll runs async_call (submit) + the hand-rolled httpx poll.
    _mount_image_succeeded(provider)
    task = asyncio.run(provider.get_image_task(task.task_id))
    img = provider._fake_image  # type: ignore[attr-defined]
    kw = img.async_kwargs
    assert kw["model"] == "wanx2.1-t2i-turbo"
    assert kw["prompt"] == "a cat"
    assert kw["size"] == "1024*1024"  # 'x' -> '*'
    assert kw["seed"] == 7 and kw["n"] == 1 and kw["negative_prompt"] == "blurry"
    # prompt_extend is provider-specific; it is NOT a field on UnifiedImageRequest
    # and must not be read as a direct attribute — it only passes via `extra`.
    assert "prompt_extend" not in kw
    assert task.images[0].url == "https://dashscope.test/img.png"
    assert task.provider == "dashscope" and task.model == "wanx2.1-t2i-turbo"
    assert img.async_calls == 1 and img.wait_calls == []  # SDK wait bypassed
    assert img.sync_calls == 0  # no fallback
    # A second poll returns the cached terminal task without re-calling.
    asyncio.run(provider.get_image_task(task.task_id))
    assert img.async_calls == 1 and img.sync_calls == 0  # type: ignore[attr-defined]


def test_image_generate_qwen_image_uses_native_async(
    provider: DashScopeProvider,
) -> None:
    """qwen-image-2.0-pro is served via the native async path (sync_call's
    docstring restricts it to wan2.2-t2i-*)."""
    req = UnifiedImageRequest(
        model="qwen-image-2.0-pro", content=[image_text_part("a cat")]
    )
    task = asyncio.run(provider.create_image_task(req))
    _mount_image_succeeded(provider)
    task = asyncio.run(provider.get_image_task(task.task_id))
    img = provider._fake_image  # type: ignore[attr-defined]
    assert img.async_calls == 1 and img.sync_calls == 0
    assert img.async_kwargs["model"] == "qwen-image-2.0-pro"  # type: ignore[attr-defined]
    assert task.images[0].url == "https://dashscope.test/img.png"


def test_image_generate_passes_prompt_extend_via_extra(
    provider: DashScopeProvider,
) -> None:
    req = UnifiedImageRequest(
        model="wanx2.1-t2i-turbo",
        content=[image_text_part("a cat")],
        extra={"prompt_extend": True},
    )
    task = asyncio.run(provider.create_image_task(req))
    _mount_image_succeeded(provider)
    asyncio.run(provider.get_image_task(task.task_id))
    kw = provider._fake_image.async_kwargs  # type: ignore[attr-defined]
    assert kw["prompt_extend"] is True


def test_image_falls_back_to_sync_when_async_rejected(
    provider: DashScopeProvider,
) -> None:
    """When the backend rejects async submission (403 AccessDenied "does not
    support asynchronous calls") the adapter falls back to sync_call."""
    img = provider._fake_image  # type: ignore[attr-defined]
    img.reject_async = True
    req = UnifiedImageRequest(
        model="wanx2.1-t2i-turbo", content=[image_text_part("a cat")]
    )
    task = asyncio.run(provider.create_image_task(req))
    task = asyncio.run(provider.get_image_task(task.task_id))
    # async_call was attempted and rejected; sync_call completed the work.
    assert img.async_calls == 1 and img.sync_calls == 1
    assert img.sync_kwargs["model"] == "wanx2.1-t2i-turbo"  # type: ignore[attr-defined]
    assert task.status == "succeeded"
    assert task.images[0].url == "https://dashscope.test/img.png"


def test_image_falls_back_to_sync_when_async_raises_rejection(
    provider: DashScopeProvider,
) -> None:
    """An async rejection that *raises* (rather than returning an error body)
    also triggers the sync fallback."""
    img = provider._fake_image  # type: ignore[attr-defined]
    img.raise_async = "AccessDenied: does not support asynchronous calls"
    req = UnifiedImageRequest(
        model="wanx2.1-t2i-turbo", content=[image_text_part("a cat")]
    )
    task = asyncio.run(provider.create_image_task(req))
    task = asyncio.run(provider.get_image_task(task.task_id))
    assert img.async_calls == 1 and img.sync_calls == 1
    assert task.status == "succeeded"


def test_image_sync_intent_uses_sync_inline(provider: DashScopeProvider) -> None:
    """A ``sync=True`` create goes straight to the synchronous inline
    ``sync_call`` (``BaseAioApi.call``, no ``X-DashScope-Async`` header) and
    never touches the native async submit/wait path.

    This is the ``wait=true`` path: the front end asked to block, so the adapter
    must use DashScope's synchronous API — not submit an async task and poll it
    (which is the path that breaks on third-party gateways whose task poll
    endpoint returns 500 SYSTEM_ERROR).
    """
    img = provider._fake_image  # type: ignore[attr-defined]
    req = UnifiedImageRequest(
        model="wanx2.1-t2i-turbo", content=[image_text_part("a cat")]
    )
    task = asyncio.run(provider.create_image_task(req, sync=True))
    assert task.status == "pending" and img.async_calls == 0 and img.sync_calls == 0
    task = asyncio.run(provider.get_image_task(task.task_id))
    # sync_call used directly; native async submit/wait never attempted.
    assert img.async_calls == 0 and img.wait_calls == []
    assert img.sync_calls == 1
    assert img.sync_kwargs["model"] == "wanx2.1-t2i-turbo"
    assert img.sync_kwargs["base_address"] is None  # default image base (no override)
    assert task.status == "succeeded"
    assert task.images[0].url == "https://dashscope.test/img.png"


def test_image_sync_intent_is_native_async_when_false(
    provider: DashScopeProvider,
) -> None:
    """``sync=False`` (or absent) keeps the native async task path — existing
    behavior preserved for clients that want a task id back to poll themselves."""
    img = provider._fake_image  # type: ignore[attr-defined]
    req = UnifiedImageRequest(
        model="wanx2.1-t2i-turbo", content=[image_text_part("a cat")]
    )
    task = asyncio.run(provider.create_image_task(req, sync=False))
    _mount_image_succeeded(provider)
    task = asyncio.run(provider.get_image_task(task.task_id))
    assert img.async_calls == 1 and img.wait_calls == []  # SDK wait bypassed
    assert img.sync_calls == 0
    assert task.status == "succeeded"


def test_image_failed_status_is_clean_error(provider: DashScopeProvider) -> None:
    """A poll whose task is FAILED surfaces as a clean ``TaskFailedError`` —
    not an opaque AttributeError on ``resp.output.results`` (the original CI
    failure)."""
    _mount_image(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "code": "Bad Request",
                "message": "no task",
                "output": {"task_status": "FAILED"},
            },
        ),
    )
    task = asyncio.run(
        provider.create_image_task(
            UnifiedImageRequest(model="m", content=[image_text_part("x")])
        )
    )
    with pytest.raises(TaskFailedError) as ei:
        asyncio.run(provider.get_image_task(task.task_id))
    msg = str(ei.value)
    # The upstream code/message are preserved in the message for debugging.
    assert "dashscope image task" in msg
    assert "Bad Request" in msg


def test_image_propagates_sdk_error(provider: DashScopeProvider) -> None:
    """A non-rejection error from the poll (an upstream 500) surfaces as
    ProviderRequestError."""
    _mount_image(
        provider,
        lambda req: httpx.Response(500, json={"code": "InternalError", "message": "upstream down"}),
    )
    task = asyncio.run(
        provider.create_image_task(
            UnifiedImageRequest(model="m", content=[image_text_part("x")])
        )
    )
    with pytest.raises(ProviderRequestError):
        asyncio.run(provider.get_image_task(task.task_id))


def test_image_propagates_non_rejection_submit_error(
    provider: DashScopeProvider,
) -> None:
    """A submit error that is NOT an async rejection surfaces as
    ProviderRequestError (no silent fallback)."""
    img = provider._fake_image  # type: ignore[attr-defined]
    img.raise_async = "model not found"  # no rejection markers
    task = asyncio.run(
        provider.create_image_task(
            UnifiedImageRequest(model="m", content=[image_text_part("x")])
        )
    )
    with pytest.raises(ProviderRequestError):
        asyncio.run(provider.get_image_task(task.task_id))


def test_image_poll_unknown_task_is_404(provider: DashScopeProvider) -> None:
    with pytest.raises(ProviderRequestError) as ei:
        asyncio.run(provider.get_image_task("no-such-task"))
    assert "404" in str(ei.value) or "not found" in str(ei.value)


# --------------------------------------------------------------------------- #
# Wan2.x-image generation path (multimodal-generation surface)
# --------------------------------------------------------------------------- #


def test_generation_routes_wan27_image_to_generation_surface(
    provider: DashScopeProvider,
) -> None:
    """``wan2.7-image`` lives on the multimodal-generation surface, not the
    synthesis surface — it must hit ``AioImageGeneration`` and never
    ``AioImageSynthesis`` (the regression: routing it through synthesis returns
    ``400 InvalidParameter: url error``)."""
    req = UnifiedImageRequest(model="wan2.7-image", content=[image_text_part("a cat")])
    task = asyncio.run(provider.create_image_task(req))
    _mount_image_succeeded(provider, generation=True)
    task = asyncio.run(provider.get_image_task(task.task_id))
    gen = provider._fake_image_gen  # type: ignore[attr-defined]
    syn = provider._fake_image  # type: ignore[attr-defined]
    # Generation surface used; synthesis surface untouched.
    assert gen.async_calls == 1 and gen.sync_calls == 0
    assert syn.async_calls == 0 and syn.sync_calls == 0
    assert task.status == "succeeded"
    assert task.images[0].url == "https://dashscope.test/gen.png"
    assert task.model == "wan2.7-image" and task.provider == "dashscope"


def test_generation_native_async_builds_messages_shaped_kwargs(
    provider: DashScopeProvider,
) -> None:
    """The generation surface takes a messages body: text parts become
    ``{"text": ...}``` items and image parts become ``{"image": url}`` items
    inside ``messages=[{role:"user", content:[...]}]``. The generation knobs
    (size, n, seed, negative_prompt, watermark) ride as top-level kwargs."""
    req = UnifiedImageRequest(
        model="wan2.7-image",
        content=[
            image_text_part("a cat"),
            image_image_part("https://x.test/ref.png"),
        ],
        size="2K",
        n=2,
        seed=9,
        negative_prompt="blurry",
        watermark=False,
    )
    task = asyncio.run(provider.create_image_task(req))
    _mount_image_succeeded(provider, generation=True)
    asyncio.run(provider.get_image_task(task.task_id))
    gen = provider._fake_image_gen  # type: ignore[attr-defined]
    kw = gen.async_kwargs
    assert kw["model"] == "wan2.7-image"
    assert kw["messages"] == [
        {
            "role": "user",
            "content": [
                {"text": "a cat"},
                {"image": "https://x.test/ref.png"},
            ],
        }
    ]
    # size passes through verbatim (these models accept tokens like "2K").
    assert kw["size"] == "2K"
    assert kw["n"] == 2 and kw["seed"] == 9
    assert kw["negative_prompt"] == "blurry"
    assert kw["watermark"] is False
    # The SDK ``wait`` is bypassed; the poll is driven over httpx.
    assert gen.wait_calls == []


def test_generation_image_extracted_from_choices_content(
    provider: DashScopeProvider,
) -> None:
    """The finished image rides ``output.choices[].message.content[]`` as a
    ``{"image": url}`` item (matching the SDK's ``ImageGenerationResponse``), not
    ``output.results[].url``."""
    _mount_image(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "output": {
                    "task_status": "SUCCEEDED",
                    "choices": [
                        {"message": {"role": "assistant", "content": [{"image": "https://dashscope.test/a.png"}]}}
                    ],
                }
            },
        ),
    )
    req = UnifiedImageRequest(model="wan2.7-image", content=[image_text_part("x")])
    task = asyncio.run(provider.create_image_task(req))
    task = asyncio.run(provider.get_image_task(task.task_id))
    assert task.images[0].url == "https://dashscope.test/a.png"


def test_generation_falls_back_to_sync_when_async_rejected(
    provider: DashScopeProvider,
) -> None:
    """When the backend rejects async submission (403 AccessDenied "does not
    support asynchronous calls") the generation path falls back to the sync
    inline ``call`` (``BaseAioApi.call``, no ``X-DashScope-Async`` header)."""
    gen = provider._fake_image_gen  # type: ignore[attr-defined]
    gen.reject_async = True
    req = UnifiedImageRequest(model="wan2.7-image", content=[image_text_part("a cat")])
    task = asyncio.run(provider.create_image_task(req))
    task = asyncio.run(provider.get_image_task(task.task_id))
    assert gen.async_calls == 1 and gen.sync_calls == 1
    assert gen.sync_kwargs["model"] == "wan2.7-image"
    assert gen.sync_kwargs["messages"] == [
        {"role": "user", "content": [{"text": "a cat"}]}
    ]
    assert task.status == "succeeded"
    assert task.images[0].url == "https://dashscope.test/gen.png"


def test_generation_falls_back_to_sync_when_async_raises_rejection(
    provider: DashScopeProvider,
) -> None:
    """An async rejection that *raises* (rather than returning an error body)
    also triggers the sync fallback on the generation surface."""
    gen = provider._fake_image_gen  # type: ignore[attr-defined]
    gen.raise_async = "AccessDenied: does not support asynchronous calls"
    req = UnifiedImageRequest(model="wan2.7-image", content=[image_text_part("a cat")])
    task = asyncio.run(provider.create_image_task(req))
    task = asyncio.run(provider.get_image_task(task.task_id))
    assert gen.async_calls == 1 and gen.sync_calls == 1
    assert task.status == "succeeded"


def test_generation_sync_intent_uses_sync_inline(
    provider: DashScopeProvider,
) -> None:
    """A ``sync=True`` create on the generation surface goes straight to
    ``AioImageGeneration.call`` (the synchronous inline multimodal-generation
    path) and never touches async submit/wait."""
    gen = provider._fake_image_gen  # type: ignore[attr-defined]
    req = UnifiedImageRequest(model="wan2.7-image", content=[image_text_part("a cat")])
    task = asyncio.run(provider.create_image_task(req, sync=True))
    task = asyncio.run(provider.get_image_task(task.task_id))
    assert gen.async_calls == 0 and gen.wait_calls == []
    assert gen.sync_calls == 1
    assert gen.sync_kwargs["model"] == "wan2.7-image"
    assert gen.sync_kwargs["messages"] == [
        {"role": "user", "content": [{"text": "a cat"}]}
    ]
    assert task.status == "succeeded"
    assert task.images[0].url == "https://dashscope.test/gen.png"


def test_generation_failed_status_is_clean_error(provider: DashScopeProvider) -> None:
    """A FAILED task surfaces as a clean ``TaskFailedError`` — not an opaque
    AttributeError (the original CI failure mode for misrouted calls)."""
    _mount_image(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "code": "Bad Request",
                "message": "no image",
                "output": {"task_status": "FAILED"},
            },
        ),
    )
    req = UnifiedImageRequest(model="wan2.7-image", content=[image_text_part("x")])
    task = asyncio.run(provider.create_image_task(req))
    with pytest.raises(TaskFailedError) as ei:
        asyncio.run(provider.get_image_task(task.task_id))
    msg = str(ei.value)
    assert "dashscope image task" in msg
    assert "Bad Request" in msg


def test_generation_empty_choices_is_failed(provider: DashScopeProvider) -> None:
    """A SUCCEEDED response with no image items surfaces as a clean TaskFailedError."""
    _mount_image(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "output": {"task_status": "SUCCEEDED", "choices": []},
            },
        ),
    )
    req = UnifiedImageRequest(model="wan2.7-image", content=[image_text_part("x")])
    task = asyncio.run(provider.create_image_task(req))
    with pytest.raises(TaskFailedError):
        asyncio.run(provider.get_image_task(task.task_id))


def test_generation_propagates_non_rejection_submit_error(
    provider: DashScopeProvider,
) -> None:
    """A submit error that is NOT an async rejection surfaces as
    ProviderRequestError (no silent fallback) on the generation surface too."""
    gen = provider._fake_image_gen  # type: ignore[attr-defined]
    gen.raise_async = "model not found"  # no rejection markers
    req = UnifiedImageRequest(model="wan2.7-image", content=[image_text_part("x")])
    task = asyncio.run(provider.create_image_task(req))
    with pytest.raises(ProviderRequestError):
        asyncio.run(provider.get_image_task(task.task_id))


def test_generation_routes_other_image_models_to_synthesis(
    provider: DashScopeProvider,
) -> None:
    """Routing guard: ``wanx2.1-t2i-*`` (``*-t2i-*``) and ``qwen-image-*``
    (not ``*-image``) stay on the synthesis surface — they must NOT touch
    ``AioImageGeneration``."""
    for model in ("wanx2.1-t2i-turbo", "qwen-image-2.0-pro"):
        req = UnifiedImageRequest(model=model, content=[image_text_part("a cat")])
        itask = asyncio.run(provider.create_image_task(req))
        _mount_image_succeeded(provider)
        asyncio.run(provider.get_image_task(itask.task_id))
    syn = provider._fake_image  # type: ignore[attr-defined]
    gen = provider._fake_image_gen  # type: ignore[attr-defined]
    assert syn.async_calls == 2  # both models went through synthesis
    assert gen.async_calls == 0 and gen.sync_calls == 0  # never the generation surface


def test_split_sync_async_base_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Image calls route at the image (sync) base URL, video calls at the
    video (async) base URL — selected per-call via ``base_address=``, not via
    the racy module-global ``dashscope.base_http_api_url``.

    Mirrors ``config.py``'s resolution: ``base_url`` (image/sync) +
    ``extra["video_base_url"]`` (async) recorded when it differs from the image
    one.
    """
    img = FakeImageSynthesis()
    vid = FakeVideoSynthesis()
    monkeypatch.setattr(dashscope_mod, "AioImageSynthesis", img)
    monkeypatch.setattr(dashscope_mod, "AioVideoSynthesis", vid)
    p = DashScopeProvider(
        BackendConfig(
            name="dashscope",
            type="dashscope",
            api_key="ds-key",
            base_url="https://image.test",
            extra={"video_base_url": "https://video.test"},
        )
    )
    # Image native-async path: async_call submits at the image base; the poll
    # is hand-rolled over httpx (no SDK wait) and must hit the image base too —
    # slashless.
    itask = asyncio.run(
        p.create_image_task(
            UnifiedImageRequest(
                model="wanx2.1-t2i-turbo", content=[image_text_part("x")]
            )
        )
    )
    ipolled = _mount_image(
        p, lambda req: httpx.Response(200, json=_synthesis_succeeded())
    )
    asyncio.run(p.get_image_task(itask.task_id))
    assert img.async_kwargs["base_address"] == "https://image.test"
    assert ipolled, "image poll issued no request"
    assert ipolled[0] == "https://image.test/tasks/ds-task-1"
    assert not ipolled[0].endswith("/"), f"trailing slash re-introduced: {ipolled[0]}"
    # Fallback sync path also carries the image base.
    img.reject_async = True
    itask2 = asyncio.run(
        p.create_image_task(
            UnifiedImageRequest(
                model="wanx2.1-t2i-turbo", content=[image_text_part("x")]
            )
        )
    )
    asyncio.run(p.get_image_task(itask2.task_id))
    assert img.sync_kwargs["base_address"] == "https://image.test"
    # Video async_call carries the video base; the poll is hand-rolled over
    # httpx (no SDK fetch) and must hit the video base too — slashless.
    vtask = asyncio.run(
        p.create_video_task(
            UnifiedVideoRequest(model="wanx2.1-t2v-turbo", content=[text_part("x")])
        )
    )
    polled = _mount_video(
        p,
        lambda req: httpx.Response(200, json={"output": {"task_status": "SUCCEEDED"}}),
    )
    asyncio.run(p.get_video_task(vtask.task_id))
    assert vid.call_kwargs["base_address"] == "https://video.test"
    assert polled, "video poll issued no request"
    assert polled[0] == "https://video.test/tasks/vid-task-1"
    assert not polled[0].endswith("/"), f"trailing slash re-introduced: {polled[0]}"


def test_poll_routes_through_image_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: after an async image task is created, polling for its
    result must hit ``DASHSCOPE_IMAGE_BASE_URL`` (the proxy), not the SDK's
    hardcoded ``https://dashscope.aliyuncs.com/api/v1/tasks/`` default.

    The root cause was that the SDK's ``AioImageGeneration.wait`` /
    ``AioImageSynthesis.wait`` / ``AioVideoSynthesis.fetch`` overrides called
    ``super().wait(task, api_key, workspace=..., wait_timeout=...)`` /
    ``super().fetch(task, api_key=..., workspace=...)`` with no ``**kwargs``, so
    a per-call ``base_address=`` never reached ``AsyncAioTaskGetMixin._get`` and
    the poll fell back to the module-global ``dashscope.base_http_api_url``. With
    split sync/async URLs the proxy key is invalid at the real host (401
    InvalidApiKey), so generation always failed after submit succeeded.

    This drives the *real* patched SDK classes (not the fakes, which replace
    them) and asserts the single poll request URL is the proxy.
    """
    from dashscope.api_entities.dashscope_response import DashScopeAPIResponse
    from dashscope.api_entities.http_request import HttpRequest

    captured: list[str] = []

    async def fake_aio_call(self):  # type: ignore[no-untyped-def]
        captured.append(self.url)
        return DashScopeAPIResponse(
            request_id="r",
            status_code=200,
            code=None,
            message=None,
            output={
                "task_status": "SUCCEEDED",
                "task_id": "t",
                "results": [{"url": "https://x/y.png"}],
                "video_url": "https://x/v.mp4",
                "model": "m",
            },
        )

    monkeypatch.setattr(HttpRequest, "aio_call", fake_aio_call)

    base = "https://ai.ctaigw.cn/v1"
    asyncio.run(
        dashscope_mod.AioImageSynthesis.wait("syn-1", api_key="k", base_address=base)
    )
    asyncio.run(
        dashscope_mod.AioImageGeneration.wait("gen-1", api_key="k", base_address=base)
    )
    asyncio.run(
        dashscope_mod.AioVideoSynthesis.fetch("vid-1", api_key="k", base_address=base)
    )

    assert captured, "no poll request was issued"
    assert all(u.startswith(base) for u in captured), (
        f"polls bypassed the proxy base URL: {captured}"
    )
    assert not any("dashscope.aliyuncs.com" in u for u in captured), (
        f"polls hit the hardcoded default host instead of the proxy: {captured}"
    )
    assert all("/tasks/" in u for u in captured), (
        f"polls did not hit the tasks endpoint: {captured}"
    )


def test_base_url_forwarding_install_is_idempotent() -> None:
    """``_install_base_url_forwarding`` must be a no-op on a second call.

    The marker guard reads the raw classmethod object from the class dict
    (not ``cls.wait``, which triggers the classmethod descriptor and hides the
    marker). Re-calling the installer must leave the bound ``wait``/``fetch``
    wrappers untouched — otherwise the "Bound at import time, once" contract is
    violated and a hot-reload / explicit re-call would silently re-patch.
    """
    surfaces = (
        dashscope_mod.AioImageGeneration,
        dashscope_mod.AioImageSynthesis,
        dashscope_mod.AioVideoSynthesis,
    )
    before = [(cls.__dict__.get("wait"), cls.__dict__.get("fetch")) for cls in surfaces]
    dashscope_mod._install_base_url_forwarding()
    dashscope_mod._install_base_url_forwarding()
    after = [(cls.__dict__.get("wait"), cls.__dict__.get("fetch")) for cls in surfaces]
    assert before == after, (
        "idempotency guard failed: _install_base_url_forwarding() re-patched "
        f"an already-patched surface instead of skipping (before={before}, "
        f"after={after})"
    )
    assert all(getattr(w, "_mm_gateway_forwarding", False) for w, _ in after), (
        "forwarding marker missing from an installed wait wrapper"
    )


def test_video_create_maps_params_and_response(provider: DashScopeProvider) -> None:
    req = UnifiedVideoRequest(
        model="wanx2.1-t2v-turbo",
        content=[text_part("a cat playing"), image_part("https://x.test/f.png")],
        ratio="16:9",
        duration=5,
        seed=42,
        prompt_extend=True,
    )
    task = asyncio.run(provider.create_video_task(req))
    kw = provider._fake_video.call_kwargs  # type: ignore[attr-defined]
    assert (
        task.task_id == "vid-task-1"
        and task.status == "pending"
        and task.model == "wanx2.1-t2v-turbo"
    )
    assert kw["prompt"] == "a cat playing"
    assert kw["img_url"] == "https://x.test/f.png"
    assert kw["ratio"] == "16:9" and kw["duration"] == 5 and kw["seed"] == 42
    assert kw["prompt_extend"] is True


def test_video_create_rejected_submit_yields_clean_error(
    provider: DashScopeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A submit the upstream rejects comes back without ``output`` (the SDK's
    envelope of a non-200 answer, e.g. a DashScope-compatible gateway's 503 for a
    path outside its API root): the adapter reports the upstream status and code
    rather than crashing on ``None.task_id``.
    """

    async def rejected(**kwargs: Any) -> Any:
        return SimpleNamespace(status_code=503, code="Unknown", message="", output=None)

    monkeypatch.setattr(provider._fake_video, "async_call", rejected)  # type: ignore[attr-defined]
    req = UnifiedVideoRequest(model="wanx2.1-t2v-turbo", content=[text_part("a cat")])
    with pytest.raises(ProviderRequestError) as exc:
        asyncio.run(provider.create_video_task(req))
    assert "HTTP 503" in str(exc.value) and "code=Unknown" in str(exc.value)
    assert exc.value.details["upstream_status"] == 503


def test_video_poll_reads_model_from_response(provider: DashScopeProvider) -> None:
    _mount_video(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "output": {
                    "task_status": "SUCCEEDED",
                    "video_url": "https://dashscope.test/v.mp4",
                    "model": "wanx2.1-t2v-plus",
                },
            },
        ),
    )
    task = asyncio.run(provider.get_video_task("vid-task-1"))
    assert task.status == "succeeded"
    assert task.model == "wanx2.1-t2v-plus"
    assert task.video_urls == ["https://dashscope.test/v.mp4"]


def test_video_poll_failed(provider: DashScopeProvider) -> None:
    _mount_video(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "output": {"task_status": "FAILED", "message": "boom"},
            },
        ),
    )
    task = asyncio.run(provider.get_video_task("vid-task-1"))
    assert task.status == "failed" and task.error == "boom"


def test_video_poll_slashed_url_does_not_500(provider: DashScopeProvider) -> None:
    """Regression for the CI E2E failure (run 31263106466, job
    93117291883): the proxy ``ai.ctaigw.cn`` returns ``500 SYSTEM_ERROR`` for
    ``GET /v1/tasks/{id}/`` (trailing slash) but 200 for the slashless form.
    The SDK's ``_build_api_request`` re-appended the slash, so every poll 500'd
    upstream; ``from_api_response`` then omitted ``output`` and the adapter
    crashed on ``status.output.task_status`` (502 to the frontend). The poll now
    goes out slashless over httpx.
    """
    captured = _mount_video(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "output": {"task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"},
            },
        ),
    )
    asyncio.run(provider.get_video_task("c39ebb62"))
    assert captured, "no poll request issued"
    assert not captured[0].endswith("/"), f"trailing slash re-introduced: {captured[0]}"
    assert "/tasks/c39ebb62" in captured[0]


def test_video_poll_upstream_500_yields_clean_502(
    provider: DashScopeProvider,
) -> None:
    """When the upstream poll returns non-200 (the 500 SYSTEM_ERROR shape),
    the adapter must raise a clean ``ProviderRequestError`` rather than
    dereference a missing ``output`` and crash with ``AttributeError``.
    """
    _mount_video(
        provider,
        lambda req: httpx.Response(
            500, json={"code": "SYSTEM_ERROR", "message": "internal"}
        ),
    )
    with pytest.raises(ProviderRequestError) as exc:
        asyncio.run(provider.get_video_task("vid-task-1"))
    assert "HTTP 500" in str(exc.value)


def test_video_poll_missing_output_yields_clean_502(
    provider: DashScopeProvider,
) -> None:
    """A 200 with no ``output`` block (an upstream error envelope) must surface
    as a ``ProviderRequestError``, not crash on ``None.task_status``.
    """
    _mount_video(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "code": "AccessDenied",
                "message": "no output for you",
            },
        ),
    )
    with pytest.raises(ProviderRequestError) as exc:
        asyncio.run(provider.get_video_task("vid-task-1"))
    assert "no output" in str(exc.value)


def test_video_poll_non_json_body_yields_clean_502(
    provider: DashScopeProvider,
) -> None:
    """A non-JSON upstream body must not crash ``resp.json()``; it surfaces as a
    ``ProviderRequestError``."""
    _mount_video(
        provider,
        lambda req: httpx.Response(
            200, content=b"<html>bad</html>", headers={"content-type": "text/html"}
        ),
    )
    with pytest.raises(ProviderRequestError) as exc:
        asyncio.run(provider.get_video_task("vid-task-1"))
    assert "non-JSON" in str(exc.value)


def test_video_poll_maps_usage(provider: DashScopeProvider) -> None:
    _mount_video(
        provider,
        lambda req: httpx.Response(
            200,
            json={
                "output": {
                    "task_status": "SUCCEEDED",
                    "video_url": "https://x/v.mp4",
                    "model": "wanx2.1-t2v-turbo",
                },
                "usage": {"video_count": 1, "video_duration": 5, "video_ratio": "16:9"},
            },
        ),
    )
    task = asyncio.run(provider.get_video_task("vid-task-1"))
    assert task.status == "succeeded"
    assert task.usage is not None
    assert task.usage.video_count == 1 and task.usage.video_duration == 5
    assert task.usage.extra == {"video_ratio": "16:9"}


# --------------------------------------------------------------------------- #
# Wan 3.x: the native media body
# --------------------------------------------------------------------------- #


def _mount_submit(provider: DashScopeProvider, reply: httpx.Response | None = None) -> list[httpx.Request]:
    """Capture the native submit (and answer it with ``reply`` or a pending task)."""
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return reply or httpx.Response(200, json={"output": {"task_id": "wan3-task", "task_status": "PENDING"}})

    provider._client_video = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    return seen


def test_wan3_first_frame_mode_sends_frames_and_drops_references(provider: DashScopeProvider) -> None:
    seen = _mount_submit(provider)
    task = asyncio.run(
        provider.create_video_task(
            UnifiedVideoRequest(
                model="wan3.0-video-prime",
                content=[
                    text_part("One continuous shot, no cuts. Rosie waves."),
                    image_part("data:image/png;base64,AAA", "first_frame"),
                    image_part("data:image/png;base64,BBB", "last_frame"),
                    image_part("data:image/png;base64,CCC", "reference_image"),
                ],
                width=1920,
                height=1080,
                duration=45,
                seed=4294967295,
                generate_audio=True,
                prompt_extend=False,
                watermark=False,
            )
        )
    )
    assert task.task_id == "wan3-task"
    assert provider._fake_video.call_kwargs is None  # type: ignore[attr-defined]  # not the SDK path
    request = seen[0]
    assert str(request.url) == "https://dashscope.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis"
    assert request.headers["X-DashScope-Async"] == "enable"
    body = json.loads(request.content)
    assert body["model"] == "wan3.0-video-prime"
    assert body["input"]["prompt"] == "One continuous shot, no cuts. Rosie waves."
    assert body["input"]["media"] == [
        {"type": "first_frame", "url": "data:image/png;base64,AAA"},
        {"type": "last_frame", "url": "data:image/png;base64,BBB"},
    ]
    assert body["parameters"] == {
        "resolution": "1080P",
        "ratio": "16:9",
        "duration": 30,
        "audio": True,
        "seed": 2147483647,
        "prompt_extend": False,
        "watermark": False,
    }


def test_wan3_reference_mode_caps_each_kind(provider: DashScopeProvider) -> None:
    seen = _mount_submit(provider)
    content = [text_part("Image 1 is Sammy. Shot 1 [0-3s]: he waves.")]
    content += [image_part(f"https://img.test/{i}.png", "reference_image") for i in range(12)]
    content += [video_part("https://vid.test/a.mp4"), audio_part("https://aud.test/a.wav")]
    asyncio.run(
        provider.create_video_task(
            UnifiedVideoRequest(model="wan3.0-video", content=content, resolution="720p", duration=1)
        )
    )
    body = json.loads(seen[0].content)
    kinds = [m["type"] for m in body["input"]["media"]]
    assert kinds.count("reference_image") == 10
    assert kinds[-2:] == ["reference_video", "reference_audio"]
    assert body["parameters"] == {"resolution": "720P", "duration": 2}


def test_wan3_submit_error_surfaces_the_upstream_code(provider: DashScopeProvider) -> None:
    _mount_submit(
        provider,
        httpx.Response(400, json={"code": "InvalidParameter", "message": "The two modes are mutually exclusive."}),
    )
    with pytest.raises(ProviderRequestError) as err:
        asyncio.run(
            provider.create_video_task(UnifiedVideoRequest(model="wan3.0-video-prime", content=[text_part("x")]))
        )
    assert err.value.details["upstream_code"] == "InvalidParameter"
    assert "mutually exclusive" in str(err.value)


# -- Model-specific request shapes (2026-10 model refresh) ------------------ #


@pytest.mark.parametrize(("model", "generation"), [
    ("wan2.7-image-pro", True),
    ("wan2.7-image", True),
    ("wan2.6-image", True),
    ("wan2.6-t2i", True),  # the new T2I protocol: messages on the generation surface
    ("wan2.5-t2i-preview", False),
    ("wan2.2-t2i-flash", False),
    ("wanx2.1-t2i-turbo", False),
    ("qwen-image-3.0-pro", False),
    ("qwen-image-2.0-pro", False),
])
def test_image_surface_per_model(model: str, generation: bool) -> None:
    assert DashScopeProvider._is_generation_model(model) is generation


def test_qwen_image_edit_goes_to_the_generation_surface_synchronously(provider: DashScopeProvider) -> None:
    """Qwen-Image with an input image is an edit: a messages body on the generation surface, called synchronously,
    because the synthesis surface and the generation surface's async submit both refuse it."""
    gen = provider._fake_image_gen  # type: ignore[attr-defined]
    syn = provider._fake_image  # type: ignore[attr-defined]
    req = UnifiedImageRequest(
        model="qwen-image-2.0-pro",
        content=[image_text_part("move the block to the barn"), image_image_part(url="https://x.test/frame.png")],
    )
    task = asyncio.run(provider.create_image_task(req))
    task = asyncio.run(provider.get_image_task(task.task_id))
    assert gen.async_calls == 0 and gen.sync_calls == 1
    assert syn.async_calls == 0
    content = gen.sync_kwargs["messages"][0]["content"]
    assert {"text": "move the block to the barn"} in content
    assert any(part.get("image") == "https://x.test/frame.png" for part in content)
    assert task.status == "succeeded"
    # An edit takes at most three input images
    from mm_gateway.models.limits import limits_for
    assert limits_for("qwen-image-2.0-pro", "image").max_input_images == 3
    # Without an input image it stays on the synthesis surface
    assert DashScopeProvider._is_generation_model("qwen-image-2.0-pro", edit=True) is True
    assert DashScopeProvider._is_generation_model("wan2.5-t2i-preview", edit=True) is False


def test_i2v_models_send_a_resolution_tier_not_a_size(provider: DashScopeProvider) -> None:
    req = UnifiedVideoRequest(
        model="wan2.6-i2v-flash", content=[text_part("waves"), image_part("https://x.test/f.png")],
        width=1920, height=1080, ratio="16:9", duration=10,
    )
    asyncio.run(provider.create_video_task(req))
    kw = provider._fake_video.call_kwargs  # type: ignore[attr-defined]
    assert kw["resolution"] == "1080P" and kw["img_url"] == "https://x.test/f.png"
    # The output follows the input image, so neither a size nor a ratio is sent.
    assert "size" not in kw and "ratio" not in kw
    assert kw["duration"] == 10


def test_wan27_t2v_sends_resolution_and_ratio(provider: DashScopeProvider) -> None:
    req = UnifiedVideoRequest(model="wan2.7-t2v", content=[text_part("a city")],
                              width=1280, height=720, duration=12)
    asyncio.run(provider.create_video_task(req))
    kw = provider._fake_video.call_kwargs  # type: ignore[attr-defined]
    assert kw["resolution"] == "720P" and kw["ratio"] == "16:9" and "size" not in kw


def test_legacy_t2v_keeps_the_exact_size(provider: DashScopeProvider) -> None:
    req = UnifiedVideoRequest(model="wan2.6-t2v", content=[text_part("a city")],
                              width=1920, height=1080, duration=8)
    asyncio.run(provider.create_video_task(req))
    kw = provider._fake_video.call_kwargs  # type: ignore[attr-defined]
    assert kw["size"] == "1920*1080" and "resolution" not in kw


def test_happyhorse_modes_send_their_native_media(provider: DashScopeProvider) -> None:
    seen = _mount_submit(provider)
    images = [image_part("https://x.test/a.png"), image_part("https://x.test/b.png", "reference_image")]
    for model, content in (
        ("happyhorse-1.1-t2v", [text_part("a horse runs")]),
        ("happyhorse-1.1-i2v", [text_part("it runs"), image_part("https://x.test/a.png")]),
        ("happyhorse-1.1-r2v", [text_part("[Image 1] meets [Image 2]"), *images]),
    ):
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(
            model=model, content=content, width=1280, height=720, duration=20, generate_audio=True,
            prompt_extend=True, watermark=False)))
    t2v, i2v, r2v = (json.loads(r.content) for r in seen)
    assert "media" not in t2v["input"]
    assert t2v["parameters"] == {"resolution": "720P", "duration": 15, "watermark": False, "ratio": "16:9"}
    # Image-to-video keeps the frame's ratio: no ratio parameter.
    assert i2v["input"]["media"] == [{"type": "first_frame", "url": "https://x.test/a.png"}]
    assert "ratio" not in i2v["parameters"]
    # Every reference-to-video image is a reference; HappyHorse has no audio or prompt_extend switch.
    assert r2v["input"]["media"] == [{"type": "reference_image", "url": "https://x.test/a.png"},
                                     {"type": "reference_image", "url": "https://x.test/b.png"}]
    assert "audio" not in r2v["parameters"] and "prompt_extend" not in r2v["parameters"]


def test_wan27_i2v_sends_frames_and_driving_audio(provider: DashScopeProvider) -> None:
    seen = _mount_submit(provider)
    asyncio.run(provider.create_video_task(UnifiedVideoRequest(
        model="wan2.7-i2v",
        content=[text_part("she sings"), image_part("https://x.test/last.png", "last_frame"),
                 image_part("https://x.test/first.png", "first_frame"),
                 image_part("https://x.test/ref.png", "reference_image"),
                 audio_part("https://x.test/song.mp3"), video_part("https://x.test/clip.mp4")],
        width=640, height=480, duration=1, negative_prompt="blur", prompt_extend=False, seed=7,
    )))
    body = json.loads(seen[0].content)
    assert body["input"]["media"] == [
        {"type": "first_frame", "url": "https://x.test/first.png"},
        {"type": "last_frame", "url": "https://x.test/last.png"},
        {"type": "driving_audio", "url": "https://x.test/song.mp3"},
    ]
    assert body["input"]["negative_prompt"] == "blur"
    # 480 snaps to the nearest wan2.7-i2v tier and the duration to its 2 s floor.
    assert body["parameters"] == {"resolution": "720P", "duration": 2, "seed": 7, "prompt_extend": False}


# -- HappyWan (2026-12-07): the all-in-one body with more room ------------- #


def test_happywan_frames_mode_sends_its_parameters_and_drops_references(provider: DashScopeProvider) -> None:
    seen = _mount_submit(provider)
    asyncio.run(provider.create_video_task(UnifiedVideoRequest(
        model="happywan-prime",
        content=[text_part("The pumpkin opens."), image_part("https://x.test/first.png", "first_frame"),
                 image_part("https://x.test/last.png", "last_frame"),
                 image_part("https://x.test/ref.png", "reference_image"), video_part("https://x.test/clip.mp4")],
        width=1920, height=1080, duration=60, seed=7, prompt_extend=True, generate_audio=False,
        return_last_frame=True, output_format="MOV", watermark=True,
    )))
    request = seen[0]
    assert str(request.url) == "https://dashscope.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis"
    assert request.headers["X-DashScope-Async"] == "enable"
    body = json.loads(request.content)
    assert body["model"] == "happywan-prime" and body["input"]["prompt"] == "The pumpkin opens."
    # Frames and references are exclusive: the frames are kept
    assert body["input"]["media"] == [{"type": "first_frame", "url": "https://x.test/first.png"},
                                      {"type": "last_frame", "url": "https://x.test/last.png"}]
    # 60 s is clamped to 45; HappyWan has no seed or prompt_extend
    assert body["parameters"] == {"resolution": "1080P", "ratio": "16:9", "duration": 45, "audio": False,
                                  "return_last_frame": True, "output_format": "mov", "watermark": True}


def test_happywan_reference_mode_caps_each_kind(provider: DashScopeProvider) -> None:
    seen = _mount_submit(provider)
    content = [text_part("Image 1 dances with Video 1 to Audio 1.")]
    content += [image_part(f"https://img.test/{i}.png", "reference_image") for i in range(52)]
    content += [video_part(f"https://vid.test/{i}.mp4") for i in range(11)]
    content += [audio_part(f"https://aud.test/{i}.wav") for i in range(11)]
    asyncio.run(provider.create_video_task(
        UnifiedVideoRequest(model="happywan", content=content, duration=-1, output_format="webm")
    ))
    body = json.loads(seen[0].content)
    kinds = [m["type"] for m in body["input"]["media"]]
    assert [kinds.count(k) for k in ("reference_image", "reference_video", "reference_audio")] == [50, 10, 10]
    # -1 lets the model choose the length; webm is not a format HappyWan writes, so it is not sent
    assert body["parameters"] == {"duration": -1}


def test_happywan_edit_and_extension_keep_the_inputs_ratio(provider: DashScopeProvider) -> None:
    seen = _mount_submit(provider)
    for task_type in ("edit", "extend"):
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(
            model="happywan", content=[text_part("Make Video 1 clay."), video_part("https://vid.test/a.mp4")],
            width=1280, height=720, duration=8, extra={"reference_task_type": task_type},
        )))
    edit, extend = (json.loads(r.content)["parameters"] for r in seen)
    # An edit keeps the input's length too; an extension's duration is the new footage's
    assert edit == {"resolution": "720P", "ratio": "adaptive", "duration": -1, "reference_task_type": "edit"}
    assert extend == {"resolution": "720P", "ratio": "adaptive", "duration": 8, "reference_task_type": "extend"}


def test_happywan_refused_on_the_dashscope_domain_says_where_it_is_served(provider: DashScopeProvider) -> None:
    refusal = httpx.Response(400, json={"code": "InvalidParameter", "message": "The model is not available."})
    _mount_submit(provider, refusal)
    with pytest.raises(ProviderRequestError) as err:
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(model="happywan", content=[text_part("x")])))
    assert "served only on the workspace domain" in str(err.value) and "maas.aliyuncs.com/api/v1" in str(err.value)
    assert err.value.details["upstream_code"] == "InvalidParameter"
    # Another model on the DashScope domain, or HappyWan on the workspace domain: the upstream's answer alone
    with pytest.raises(ProviderRequestError) as err:
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(model="wan3.0-video", content=[text_part("x")])))
    assert "workspace domain" not in str(err.value)
    provider._video_base = "https://llm-abc.cn-beijing.maas.aliyuncs.com/api/v1"
    seen = _mount_submit(provider, refusal)
    with pytest.raises(ProviderRequestError) as err:
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(model="happywan", content=[text_part("x")])))
    assert "workspace domain" not in str(err.value)
    assert str(seen[0].url) == (
        "https://llm-abc.cn-beijing.maas.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis"
    )


def test_happywan_poll_returns_the_last_frame_as_the_cover(provider: DashScopeProvider) -> None:
    polled = _mount_video(provider, lambda req: httpx.Response(200, json={
        "output": {"task_status": "SUCCEEDED", "video_url": "https://x/v.mp4", "last_frame_url": "https://x/last.jpg"},
        "usage": {"video_count": 1, "duration": 13.24, "input_video_duration": 6.62, "output_video_duration": 6.62,
                  "fps": 24, "SR": 720, "ratio": "16:9"},
    }))
    provider._video_base = "https://llm-abc.cn-beijing.maas.aliyuncs.com/api/v1"
    task = asyncio.run(provider.get_video_task("hw-task"))
    assert polled == ["https://llm-abc.cn-beijing.maas.aliyuncs.com/api/v1/tasks/hw-task"]
    assert task.status == "succeeded"
    assert task.video_urls == ["https://x/v.mp4"] and task.cover_url == "https://x/last.jpg"
    assert task.usage is not None and task.usage.extra["output_video_duration"] == 6.62
    # The seconds made and the seconds read (an extension's source), both billed
    assert task.usage.video_duration == 6.62 and task.usage.input_video_duration == 6.62


@pytest.mark.parametrize(("video_base", "offered"), [
    (None, False),  # the SDK default, dashscope.aliyuncs.com
    ("https://dashscope-intl.aliyuncs.com/api/v1", False),
    ("https://cn-hongkong.dashscope.aliyuncs.com/api/v1", False),
    ("https://llm-abc.cn-beijing.maas.aliyuncs.com/api/v1", True),
    ("https://ai.proxy.test/api/v1", True),  # a DashScope-compatible gateway may serve it
])
def test_happywan_is_offered_only_where_it_can_answer(video_base: str | None, offered: bool) -> None:
    backend = BackendConfig(name="dashscope", type="dashscope", api_key="ds-key", base_url=video_base)
    models = DashScopeProvider(backend).video_models
    assert ({"happywan", "happywan-prime"} <= set(models)) is offered
    # Every other model stays, in order
    assert [m for m in models if not m.startswith("happywan")] == [
        m for m in DashScopeProvider.video_models if not m.startswith("happywan")]
    # The class list is untouched, newest first; happywan-prime-us (US (Virginia) only) is pinned, not offered
    assert DashScopeProvider.video_models[:2] == ["happywan", "happywan-prime"]
    assert "happywan-prime-us" not in DashScopeProvider.video_models
    assert all(dashscope_mod.native_media_model(m) for m in ("happywan", "happywan-prime", "happywan-prime-us"))


def test_happywan_operation_picks_its_task(provider: DashScopeProvider) -> None:
    seen = _mount_submit(provider)
    for operation in ("edit", "extend", "generate"):
        asyncio.run(provider.create_video_task(UnifiedVideoRequest(
            model="happywan", content=[text_part("Extend Video 1 after its end."), video_part("https://vid.test/a.mp4")],
            width=1280, height=720, duration=8, operation=operation,
        )))
    edit, extend, generate = (json.loads(r.content)["parameters"] for r in seen)
    # The neutral operation is HappyWan's task: an edit keeps the input's ratio and length, an extension its ratio
    assert edit == {"resolution": "720P", "ratio": "adaptive", "duration": -1, "reference_task_type": "edit"}
    assert extend == {"resolution": "720P", "ratio": "adaptive", "duration": 8, "reference_task_type": "extend"}
    # A new video leaves the task to the model (auto)
    assert generate == {"resolution": "720P", "ratio": "16:9", "duration": 8}


def test_wan3_poll_reports_the_seconds_made_and_none_read(provider: DashScopeProvider) -> None:
    _mount_video(provider, lambda req: httpx.Response(200, json={
        "output": {"task_status": "SUCCEEDED", "video_url": "https://x/v.mp4"},
        "usage": {"video_count": 1, "duration": 27.04, "input_video_duration": 0.0, "output_video_duration": 27.04,
                  "fps": 24, "SR": 720, "ratio": "16:9"},
    }))
    task = asyncio.run(provider.get_video_task("t-27"))
    # Fractions survive (the old integer field dropped them, and Wan 3.x's keys were never read)
    assert task.usage is not None and task.usage.video_duration == 27.04 and task.usage.input_video_duration is None
