"""What a backend cannot carry is said in what it can (docs/design/unification.md#best-effort)."""

from __future__ import annotations

import pytest

from mm_gateway.best_effort import BEST_EFFORT_NATIVE, adapt_request, family_of
from mm_gateway.models.limits import limits_for
from mm_gateway.observability.httplog import _truncate
from mm_gateway.providers.dashscope import happywan_body, wan3_body
from mm_gateway.schemas.image import ImageImagePart, UnifiedImageRequest, image_part
from mm_gateway.schemas.image import text_part as image_text
from mm_gateway.schemas.music import UnifiedMusicRequest
from mm_gateway.schemas.music import text_part as music_text
from mm_gateway.schemas.video import UnifiedVideoRequest
from mm_gateway.schemas.video import text_part as video_text


def image(prompt: str = "a dog", **fields) -> UnifiedImageRequest:
    return UnifiedImageRequest(model=fields.pop("model", "doubao-seedream-5.0-pro"),
                               content=[image_text(prompt), *fields.pop("parts", [])], **fields)


def video(prompt: str = "a dog runs", **fields) -> UnifiedVideoRequest:
    return UnifiedVideoRequest(model=fields.pop("model", "wan3.0-video-prime"),
                               content=[video_text(prompt), *fields.pop("parts", [])], **fields)


def actions(adjustments) -> dict[str, str]:
    return {a.parameter: a.action for a in adjustments}


def seedream(request):
    return adapt_request(request, "volcengine", "image", limits_for(request.model, "image"))


def wan(request):
    return adapt_request(request, "dashscope", "video", limits_for(request.model, "video"))


class TestNegativePrompt:
    def test_merged_into_the_prompt_of_a_backend_without_the_field(self):
        adapted, adjustments = seedream(image(negative_prompt="text, watermark"))
        assert adapted.prompt() == "a dog\nAvoid: text, watermark."
        assert adapted.negative_prompt is None
        assert actions(adjustments) == {"negative_prompt": "merged"}

    def test_reaches_wan_3_on_the_wire(self):
        adapted, _ = wan(video(negative_prompt="morphing, flicker"))
        body = wan3_body(adapted)
        assert "Avoid: morphing, flicker." in body["input"]["prompt"]
        assert "negative_prompt" not in str(body["parameters"])

    def test_a_backend_with_the_field_keeps_it(self):
        request = image(model="wanx2.1-t2i-turbo", negative_prompt="text")
        adapted, adjustments = adapt_request(request, "dashscope", "image", limits_for(request.model, "image"))
        assert adapted.negative_prompt == "text" and adapted.prompt() == "a dog"
        assert "negative_prompt" not in actions(adjustments)

    def test_does_not_repeat_what_the_prompt_already_says(self):
        adapted, _ = seedream(image("a dog. Avoid: extra limbs, watermark.", negative_prompt="watermark, Extra Limbs, logo"))
        assert adapted.prompt().endswith("Avoid: logo.")

    def test_all_already_said_adds_nothing_and_is_not_a_loss(self):
        adapted, adjustments = seedream(image("no text here", negative_prompt="text"))
        assert adapted.prompt() == "no text here"
        assert adapted.negative_prompt is None
        assert actions(adjustments) == {"negative_prompt": "merged"}

    def test_a_longer_word_does_not_count_as_saying_it(self):
        adapted, _ = seedream(image("a soft texture", negative_prompt="text"))
        assert adapted.prompt().endswith("Avoid: text.")


class TestWords:
    def test_style_merged_where_there_is_no_field_kept_where_there_is(self):
        adapted, _ = seedream(image(style="film noir"))
        assert adapted.prompt().endswith("Style: film noir.")
        request = image(model="gpt-image-1", style="vivid")
        kept, _ = adapt_request(request, "openai", "image", limits_for(request.model, "image"))
        assert kept.style == "vivid" and kept.prompt() == "a dog"

    def test_a_fixed_camera_said_to_wan_and_seedance_2_and_kept_for_seedance_1(self):
        assert "camera stays fixed" in wan(video(camera_fixed=True))[0].prompt()
        assert wan(video(camera_fixed=False))[0].prompt() == "a dog runs"
        # camera_fixed is a Seedance 1.0 parameter: Seedance 2.x is told in words
        request = video(model="doubao-seedance-2-0-260128", camera_fixed=True)
        said, adjustments = adapt_request(request, "volcengine", "video", limits_for(request.model, "video"))
        assert said.camera_fixed is None and "camera stays fixed" in said.prompt()
        assert actions(adjustments) == {"camera_fixed": "merged"}
        request = video(model="doubao-seedance-1-0-pro-250528", camera_fixed=True)
        kept, _ = adapt_request(request, "volcengine", "video", limits_for(request.model, "video"))
        assert kept.camera_fixed is True and kept.prompt() == "a dog runs"

    def test_a_transparent_background_asked_for_in_words(self):
        adapted, _ = seedream(image(background="transparent"))
        assert "plain background" in adapted.prompt()
        assert seedream(image(background="auto"))[0].prompt() == "a dog"

    def test_silence_said_to_a_model_with_sound_and_no_switch(self):
        request = video(model="gemini-omni-1.1-flash", generate_audio=False)
        adapted, _ = adapt_request(request, "google", "video", limits_for(request.model, "video"))
        assert "Silent" in adapted.prompt()

    def test_music_negative_prompt_merged_where_there_is_no_field(self):
        request = UnifiedMusicRequest(model="music-2.6", content=[music_text("a calm piano")], negative_prompt="drums")
        adapted, _ = adapt_request(request, "minimax", "music", limits_for(request.model, "music"))
        assert adapted.prompt().endswith("Avoid: drums.")
        kept, _ = adapt_request(request, "mureka", "music", limits_for(request.model, "music"))
        assert kept.negative_prompt == "drums"


class TestTranslated:
    def test_a_duration_outside_the_models_range_is_moved_into_it(self):
        adapted, adjustments = wan(video(duration=99))
        assert adapted.duration == limits_for("wan3.0-video-prime", "video").max_duration_seconds
        assert actions(adjustments) == {"duration": "translated"}
        assert wan(video(duration=5))[0].duration == 5
        # Minus one lets the model choose
        assert wan(video(duration=-1))[0].duration == -1

    def test_a_ratio_the_model_lacks_goes_to_the_nearest_it_has(self):
        adapted, adjustments = wan(video(width=1500, height=1000))
        assert adapted.ratio in limits_for("wan3.0-video-prime", "video").aspect_ratios
        assert adapted.ratio != "3:2" and actions(adjustments)["aspect_ratio"] == "translated"
        assert wan3_body(adapted)["parameters"]["ratio"] == adapted.ratio

    def test_a_ratio_it_has_is_left_alone(self):
        adapted, adjustments = wan(video(width=1920, height=1080))
        assert adapted.ratio is None and adjustments == []


class TestDropped:
    def test_what_words_cannot_ask_for_is_reported(self):
        _, adjustments = seedream(image(strength=0.4, num_inference_steps=30))
        assert actions(adjustments) == {"strength": "dropped", "num_inference_steps": "dropped"}

    def test_one_output_asks_for_nothing_more_than_a_backend_gives(self):
        assert seedream(image(n=1))[1] == []

    def test_a_seed_where_the_model_has_none_is_reported(self):
        # Seedream 3.0 and Seedance 1.0 took a seed; Seedream 4.0-5.5 and Seedance 2.x do not
        assert actions(seedream(image(seed=7, guidance_scale=2.5))[1]) == {
            "seed": "dropped", "guidance_scale": "dropped"}
        request = video(model="doubao-seedance-2-5-flash-261115", seed=7)
        _, adjustments = adapt_request(request, "volcengine", "video", limits_for(request.model, "video"))
        assert actions(adjustments) == {"seed": "dropped"}
        request = video(model="doubao-seedance-1-0-pro-250528", seed=7)
        assert adapt_request(request, "volcengine", "video", limits_for(request.model, "video"))[1] == []

    def test_happywan_has_no_seed_or_prompt_rewriting(self):
        request = video(model="happywan-prime", seed=7, prompt_extend=True, negative_prompt="flicker", duration=60,
                        generate_audio=False, return_last_frame=True, output_format="mov", watermark=False)
        adapted, adjustments = wan(request)
        assert actions(adjustments) == {"seed": "dropped", "prompt_extend": "dropped", "negative_prompt": "merged",
                                        "duration": "translated"}
        assert adapted.duration == 45 and "Avoid: flicker." in adapted.prompt()
        # Its sound switch, last frame, file format and watermark go to the model as they are
        parameters = happywan_body(adapted)["parameters"]
        assert parameters == {"duration": 45, "audio": False, "return_last_frame": True, "output_format": "mov",
                              "watermark": False}

    def test_seedance_2_frames_become_seconds(self):
        request = video(model="doubao-seedance-2-0-260128", frame_count=121)
        adapted, adjustments = adapt_request(request, "volcengine", "video", limits_for(request.model, "video"))
        assert adapted.frame_count is None and adapted.duration == round(121 / 24, 2)
        assert actions(adjustments) == {"frame_count": "translated"}

    def test_input_images_on_a_text_only_surface_are_reported(self):
        request = image(model="grok-2-image", parts=[image_part("https://x.test/a.png")])
        _, adjustments = adapt_request(request, "xai", "image", limits_for(request.model, "image"))
        assert actions(adjustments)["input_images"] == "dropped"
        assert "input_images" not in actions(seedream(image(parts=[image_part("https://x.test/a.png")]))[1])


class TestLimits:
    def test_the_clients_prompt_is_never_cut_for_what_is_merged(self):
        limit = limits_for("wan3.0-video-prime", "video").max_prompt_chars
        prompt = "x" * (limit - 30)
        adapted, _ = wan(video(prompt, negative_prompt="a very long list of things, " * 20))
        assert adapted.prompt().startswith(prompt)
        assert len(adapted.prompt()) <= limit + 1

    def test_no_room_at_all_is_reported_not_sent(self):
        limit = limits_for("wan3.0-video-prime", "video").max_prompt_chars
        adapted, adjustments = wan(video("x" * limit, negative_prompt="morphing"))
        assert adapted.prompt() == "x" * limit
        assert actions(adjustments)["negative_prompt"] == "dropped"


class TestAttempts:
    def test_the_shared_request_is_not_touched_between_attempts(self):
        request = image(negative_prompt="text", parts=[image_part("https://x.test/a.png")])
        before = len(request.content)
        first, _ = seedream(request)
        assert len(request.content) == before and request.negative_prompt == "text"
        # The next backend on the route has the field, and gets it as itself
        second, _ = adapt_request(request, "stability", "image", limits_for(request.model, "image"))
        assert second.negative_prompt == "text" and second.prompt() == "a dog"
        assert first.prompt() != second.prompt()

    def test_an_unknown_backend_gets_the_request_unchanged(self):
        request = image(negative_prompt="text", seed=1)
        assert adapt_request(request, "some-plugin", "image", limits_for(request.model, "image")) == (request, [])

    def test_every_family_is_reachable(self):
        seen = {modality: set() for modality in BEST_EFFORT_NATIVE}
        cases = [
            ("volcengine", "doubao-seedream-5.0-pro", "image"), ("dashscope", "wan2.6-t2i", "image"),
            ("dashscope", "wanx2.1-t2i-turbo", "image"), ("openai", "gpt-image-1", "image"),
            ("vertex", "imagen-4.0-generate-001", "image"), ("google", "gemini-2.5-flash-image", "image"),
            ("vertex", "gemini-2.5-flash-image", "image"), ("vertex", "veo-3.1", "video"),
            ("xai", "grok-2-image", "image"), ("flux", "flux-2-pro", "image"), ("stability", "sd3.5", "image"),
            ("openrouter", "any", "image"),
            ("volcengine", "doubao-seedance-2-0-260128", "video"),
            ("volcengine", "doubao-seedance-1-0-pro-250528", "video"), ("dashscope", "wan3.0-video", "video"),
            ("dashscope", "happywan", "video"),
            ("dashscope", "happyhorse-1.1-t2v", "video"), ("dashscope", "wan2.7-i2v", "video"),
            ("dashscope", "wan2.6-t2v", "video"), ("openai", "sora-2", "video"), ("google", "veo-3.1", "video"),
            ("vertex", "gemini-omni-1.1-flash", "video"), ("xai", "grok-imagine-video", "video"),
            ("stability", "svd", "video"), ("minimax", "MiniMax-H3", "video"), ("openrouter", "any", "video"),
            ("vidu", "viduq2", "image"), ("vidu", "viduq3-pro", "video"), ("vidu", "viduq1", "video"),
            ("vidu", "vidu2.0", "video"), ("vidu", "viduq3-mix", "video"),
            ("mureka", "any", "music"), ("udioapi", "any", "music"), ("vertex", "lyria-2", "music"),
            ("minimax", "music-2.6", "music"),
        ]
        for provider, model, modality in cases:
            seen[modality].add(family_of(provider, model, modality))
        assert seen == {modality: set(rows) for modality, rows in BEST_EFFORT_NATIVE.items()}


class TestInlineImages:
    def test_an_inline_image_has_a_uri_with_its_own_type(self):
        assert ImageImagePart(type="image", data="AAAA", mime_type="image/jpeg").uri() == "data:image/jpeg;base64,AAAA"
        assert ImageImagePart(type="image", data="AAAA").uri() == "data:image/png;base64,AAAA"
        assert ImageImagePart(type="image", url="https://x.test/a.png").uri() == "https://x.test/a.png"


class TestLogs:
    def test_an_image_no_longer_pushes_parameters_past_the_limit(self):
        body = '{"input": [{"uri": "data:image/png;base64,' + "A" * 1_000_000 + '"}], "parameters": {"seed": 7}}'
        logged = _truncate(body)
        assert '"parameters": {"seed": 7}' in logged
        assert "data:image/png;base64,<1000000 base64 chars>" in logged
        assert "truncated" not in logged

    def test_a_long_prompt_is_not_mistaken_for_base64(self):
        body = "a dog runs " * 20
        assert _truncate(body) == body


def test_route_merges_a_negative_prompt_for_a_backend_without_the_field(client, fake_provider, monkeypatch):
    monkeypatch.setattr(type(fake_provider), "name", "volcengine")
    response = client.post("/v1/images", json={
        "model": "fake-image-1",
        "input": [{"type": "text", "text": "a dog"}],
        "parameters": {"negative_prompt": "text, watermark", "seed": 7},
    })
    assert response.status_code == 202, response.text
    request = fake_provider.image_calls[0]
    assert request.prompt() == "a dog\nAvoid: text, watermark."
    assert request.negative_prompt is None and request.seed == 7


@pytest.mark.parametrize("modality", sorted(BEST_EFFORT_NATIVE))
def test_families_only_name_fields_of_their_request(modality):
    model = {"image": UnifiedImageRequest, "video": UnifiedVideoRequest, "music": UnifiedMusicRequest}[modality]
    for row in BEST_EFFORT_NATIVE[modality].values():
        assert row - {"input_images"} <= set(model.model_fields)


def test_happywan_extension_takes_only_its_video():
    from mm_gateway.schemas.video import audio_part, image_part, video_part
    content = [video_part("https://x.test/scene1.mp4"), image_part("https://x.test/sammy.png", "reference_image"),
               audio_part("https://x.test/voice.wav")]
    limits = limits_for("happywan", "video")
    extend = video(model="happywan", operation="extend", duration=24, parts=content)
    adapted, adjustments = adapt_request(extend, "dashscope", "video", limits)
    assert [p.root.type for p in adapted.content] == ["text", "video_url"]
    assert [(a.parameter, a.action) for a in adjustments if a.parameter == "input"] == [("input", "dropped")]
    # The client's request is untouched, and a new video keeps its references
    assert len(extend.content) == 4
    new = extend.model_copy(update={"operation": "generate"})
    adapted, adjustments = adapt_request(new, "dashscope", "video", limits)
    assert len(adapted.content) == 4 and not [a for a in adjustments if a.parameter == "input"]
