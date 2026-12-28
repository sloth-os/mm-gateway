"""Static, provider-neutral model capability + limits catalogue.

Each entry describes one gateway model alias (or a backend-native model id) in
terms the public API exposes: the input part *modalities* it accepts, the
generation *controls* it honors (prompt length, input image count, output
count, output dimensions, video duration, music duration, fps, etc.), and the
roles an input image/video/audio part may carry.

The values come from the providers' official documentation (verified via web
search — see ``source_urls`` on each entry). The auto-router uses this
catalogue to pick a usable backend+model whose limits accommodate a request
that omits ``model`` (or sets it to ``auto``); the ``/v1/models`` limits API
returns the same data so a client can craft a prompt for a specific model.

Only the limits that are documented and useful for routing are modelled here.
Unknown limits stay ``None`` and the router treats ``None`` as "unbounded /
not a routing constraint".

Design note: this is deliberately a *static* table, not a live query against
each provider. The catalogue is small and stable, and a live query would make
routing depend on every backend being reachable at request time. An operator
who pins a brand-new model id via ``*_MODEL`` gets a default permissive entry
(see ``limits_for``) so routing still works; they can add an explicit entry
here once the upstream publishes the limits.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Literal

# The part ``type`` values the public request envelope accepts, per modality.
Lifecycle = Literal["active", "deprecated", "retired"]


def utc_today() -> date:
    """Today's date in UTC (the lifecycle clock; tests patch it)."""
    from datetime import UTC, datetime

    return datetime.now(UTC).date()


_TEXT = "text"
_IMAGE = "image"
_LYRICS = "lyrics"
_AUDIO = "audio"
_VIDEO = "video"


@dataclass(frozen=True)
class ModelLimits:
    """One model's input/output limits, in the gateway's neutral vocabulary.

    Fields are named after the public REST request fields where possible, so
    the limits API reads naturally to a client. Every field is optional; a
    ``None`` (or empty) value means "not a routing constraint / undocumented".
    """

    modality: str
    # Input part ``type`` values the model accepts (subset of the modality's
    # allowed parts). Used to reject e.g. an image-input request against a
    # text-only image model, or a lyrics request against a prompt-only model.
    input_modalities: tuple[str, ...] = ()
    # Generation controls (map to public ``parameters`` fields).
    max_prompt_chars: int | None = None
    max_prompt_tokens: int | None = None
    max_input_images: int | None = None
    # A model that cannot work from the prompt alone (image-to-video, first-last-frame or reference-only) needs at
    # least this many input images: a request with fewer never routes to it.
    min_input_images: int | None = None
    max_output_count: int | None = None
    max_duration_seconds: float | None = None
    min_duration_seconds: float | None = None
    max_fps: int | None = None
    # Output geometry. ``aspect_ratios`` / ``supported_sizes`` are documented
    # enumerations; ``max_output_longest_side`` is a pixel ceiling used when the
    # request gives explicit ``dimensions``. Any may be empty/None.
    aspect_ratios: tuple[str, ...] = ()
    supported_sizes: tuple[str, ...] = ()
    max_output_longest_side: int | None = None
    # Per-role input support flags (image parts carry a ``role``; video/audio
    # parts too). The router checks these when a request carries that role.
    supports_image_to_image: bool | None = None
    supports_first_frame: bool | None = None
    supports_last_frame: bool | None = None
    supports_reference_video: bool | None = None
    supports_reference_audio: bool | None = None
    supports_continuation_audio: bool | None = None
    supports_lyrics: bool | None = None
    supports_reference_image: bool | None = None
    # Audio output geometry (music).
    supported_sample_rates: tuple[int, ...] = ()
    # Video models that render sound with the picture (dialogue, effects,
    # music). ``False`` = documented silent; the router never sends an
    # ``include_audio`` request there (docs/design/auto-mode.md#capabilities-native-audio).
    supports_audio_output: bool | None = None
    # Multi-shot video models render several shots, separated by hard cuts, in one request (the prompt lists the
    # shots); ``max_shots`` is how many. Enhancement models take a ``reference_video`` and return it upscaled to the
    # requested ``dimensions`` and/or interpolated to the requested ``fps``
    # (docs/design/auto-mode.md#capabilities-multi-shot-and-enhancement).
    max_shots: int | None = None
    supports_upscale: bool | None = None
    supports_frame_interpolation: bool | None = None
    # Segmentation models take a ``reference_video`` and a prompt naming the subject and return a matte: a grayscale
    # video of the same length, size and frame rate, white where the subject is
    # (docs/design/auto-mode.md#capabilities-segmentation).
    supports_segmentation: bool | None = None
    # Performance models take a driving ``reference_video`` (a person's performance: expressions, lips, head and body
    # motion, timing) and a ``first_frame`` with the character, and return the character performing it
    # (docs/design/auto-mode.md#capabilities-performance).
    supports_performance: bool | None = None
    # All-in-one models that change (``supports_video_edit``) or continue (``supports_video_extension``) a
    # ``reference_video`` when ``parameters.operation`` asks; the router never sends an edit or an extension to a
    # model not documented to do it (docs/design/auto-mode.md#capabilities-video-edit-and-extension).
    supports_video_edit: bool | None = None
    supports_video_extension: bool | None = None
    # ``True``: a ``first_frame``/``last_frame`` cannot be combined with reference images, videos or audio in one
    # request (Wan 3.0); the adapter keeps the frames and drops the references.
    exclusive_frames_and_references: bool | None = None
    # ``False``: the model has no negative prompt field; ``negative_prompt`` is merged into the prompt (best_effort.py).
    supports_negative_prompt: bool | None = None
    supports_voice_cloning: bool | None = None
    # Makes a reusable voice from a text description (``POST /v1/voices/designs``).
    supports_voice_design: bool | None = None
    supports_instructions: bool | None = None
    # Speech is never adapted to a model that lacks a control, so clients read these before they send one:
    # ``parameters.seed``; ``parameters.language`` as an ISO 639 code; a design's ``parameters.preview_text``.
    # Whether speech can time its words is ``supports_word_timestamps`` (docs/design/audio.md#what-a-model-takes).
    supports_seed: bool | None = None
    supports_language: bool | None = None
    supports_preview_text: bool | None = None
    max_voice_samples: int | None = None
    min_speed: float | None = None
    max_speed: float | None = None
    supported_file_formats: tuple[str, ...] = ()
    # Transcription (speech-to-text): the recording a model takes (its largest file, longest length and containers,
    # by file extension) and what it returns. The router never sends a request to a model documented to lack what
    # it asks for: timed segments or words, speaker labels (and how many speakers), a context prompt, key terms, or
    # its language (``supported_languages``: ISO 639-1 codes, empty when any or undocumented; speech models list the
    # languages they read the same way).
    max_input_bytes: int | None = None
    max_input_duration_seconds: float | None = None
    supported_input_formats: tuple[str, ...] = ()
    supports_segment_timestamps: bool | None = None
    supports_word_timestamps: bool | None = None
    supports_diarization: bool | None = None
    max_speakers: int | None = None
    supports_prompt: bool | None = None
    supports_keyterms: bool | None = None
    max_keyterms: int | None = None
    supported_languages: tuple[str, ...] = ()
    # Model lifecycle (ISO dates, UTC). From ``retired_on`` the model is never
    # auto-routed and a pinned request fails with ``model_retired`` unless it
    # allows a fallback; ``deprecated_on`` ranks it after active models.
    deprecated_on: str | None = None
    retired_on: str | None = None
    replacement: str | None = None
    notes: str = ""
    source_urls: tuple[str, ...] = ()

    def lifecycle(self, today: date | None = None) -> Lifecycle:
        """``active``, ``deprecated`` or ``retired`` on ``today`` (UTC)."""
        day = today or utc_today()
        if self.retired_on and day >= date.fromisoformat(self.retired_on):
            return "retired"
        if self.deprecated_on and day >= date.fromisoformat(self.deprecated_on):
            return "deprecated"
        return "active"

    def to_public_dict(self, today: date | None = None) -> dict[str, Any]:
        """Return the additive, client-facing limits object.

        Omits ``None``/empty fields so the spec stays small; clients ignore
        unknown members, so adding fields later is safe. ``lifecycle`` is always
        present so clients can tell a deprecated or retired model at a glance.
        """
        out: dict[str, Any] = {"modality": self.modality, "lifecycle": self.lifecycle(today)}
        if self.input_modalities:
            out["input_modalities"] = list(self.input_modalities)
        for key in (
            "max_prompt_chars", "max_prompt_tokens", "max_input_images", "min_input_images",
            "max_output_count", "max_duration_seconds", "min_duration_seconds",
            "max_fps", "max_output_longest_side", "max_shots",
            "max_voice_samples", "min_speed", "max_speed",
            "max_input_bytes", "max_input_duration_seconds", "max_speakers", "max_keyterms",
        ):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.aspect_ratios:
            out["aspect_ratios"] = list(self.aspect_ratios)
        if self.supported_sizes:
            out["supported_sizes"] = list(self.supported_sizes)
        if self.supported_sample_rates:
            out["supported_sample_rates"] = list(self.supported_sample_rates)
        if self.supported_file_formats:
            out["supported_file_formats"] = list(self.supported_file_formats)
        if self.supported_input_formats:
            out["supported_input_formats"] = list(self.supported_input_formats)
        if self.supported_languages:
            out["supported_languages"] = list(self.supported_languages)
        for key in (
            "supports_image_to_image", "supports_first_frame", "supports_last_frame",
            "supports_reference_video", "supports_reference_audio",
            "supports_continuation_audio", "supports_lyrics", "supports_reference_image",
            "supports_audio_output", "supports_upscale", "supports_frame_interpolation",
            "supports_segmentation", "supports_performance", "supports_video_edit", "supports_video_extension",
            "deprecated_on", "retired_on", "replacement",
            "supports_voice_cloning", "supports_voice_design", "supports_instructions",
            "supports_seed", "supports_language", "supports_preview_text",
            "exclusive_frames_and_references", "supports_negative_prompt",
            "supports_segment_timestamps", "supports_word_timestamps", "supports_diarization",
            "supports_prompt", "supports_keyterms",
        ):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.notes:
            out["notes"] = self.notes
        if self.source_urls:
            out["source_urls"] = list(self.source_urls)
        return out


# Sentinel returned when a model id has no explicit entry. It is maximally
# permissive so an operator-pinned brand-new model id still routes (every
# constraint passes); the only hard signal is the modality the caller asked for.
def _permissive(modality: str) -> ModelLimits:
    return ModelLimits(modality=modality, notes="No documented limits; routing assumes the model is permissive.")


_LIMITS: dict[str, ModelLimits] = {}
# An id one provider serves in two modalities (Vidu's viduq2 and viduq1 make videos and images): its entry for the
# second modality, consulted before ``_LIMITS``.
_MODALITY_LIMITS: dict[tuple[str, str], ModelLimits] = {}

# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #
# Lifecycle dates below are OpenAI's deprecations page (announcement -> shutdown).
_OPENAI_DEPRECATIONS = "https://developers.openai.com/api/docs/deprecations"
# gpt-image-1 / -mini: multimodal (text+image edit), sizes incl. auto, n up to 10.
_openai_img = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=32000, max_output_count=10,
    supported_sizes=("1024x1024", "1024x1536", "1536x1024", "auto"),
    notes="Output always base64; supports edits endpoint with masks.",
    source_urls=("https://platform.openai.com/docs/guides/image-generation",
                 "https://platform.openai.com/docs/api-reference/images/create"),
)
_LIMITS["gpt-image-1"] = replace(_openai_img,
    deprecated_on="2026-04-22", retired_on="2026-10-23", replacement="gpt-image-2.5-sunburst",
    notes="Output always base64; supports edits endpoint with masks. Shut down on 2026-10-23.",
    source_urls=(*_openai_img.source_urls, _OPENAI_DEPRECATIONS))
_LIMITS["gpt-image-1-mini"] = replace(_openai_img,
    deprecated_on="2026-06-02", retired_on="2026-12-01", replacement="gpt-image-2.5-flare",
    notes="Smaller/faster variant of gpt-image-1 with the same API surface; shuts down on 2026-12-01.",
    source_urls=(*_openai_img.source_urls, _OPENAI_DEPRECATIONS))
_LIMITS["gpt-image-2"] = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=32000, max_output_count=10,
    supported_sizes=("1024x1024", "1536x1024", "1024x1536", "2048x2048",
                     "2048x1152", "3840x2160", "2160x3840", "auto"),
    max_output_longest_side=3840,
    notes="Snapshot gpt-image-2-2026-04-21; arbitrary WxH (both divisible by 16, ratio 1:3-3:1), "
          "above 2560x1440 experimental; quality up to high.",
    source_urls=("https://developers.openai.com/api/docs/models/gpt-image-2",
                 "https://developers.openai.com/api/docs/guides/image-generation"),
)
# GPT Image 2.5 (2026-09-08 snapshots): Sunburst is the quality model, Flare the fastest.
_gpt_image_25 = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=32000, max_output_count=10,
    supported_sizes=("1024x1024", "1536x1024", "1024x1536", "auto"),
    max_output_longest_side=3840,
    notes="Snapshot -2026-09-08. Arbitrary WxH: sides multiples of 16, ratio 1:3-3:1, edge <= 3840, total "
          "655,360-8,294,400 px (above 2560x1440 experimental). Quality low/medium/high/xhigh/max/auto; "
          "transparent background with png/webp; edits take a mask (< 50 MB).",
    source_urls=("https://developers.openai.com/api/docs/guides/image-generation",
                 "https://developers.openai.com/api/docs/models/gpt-image-2.5-sunburst"),
)
_LIMITS["gpt-image-2.5-sunburst"] = _gpt_image_25
_LIMITS["gpt-image-2.5-flare"] = replace(_gpt_image_25,
    notes="OpenAI's fastest image model; same sizes and quality levels as gpt-image-2.5-sunburst. "
          + _gpt_image_25.notes,
    source_urls=("https://developers.openai.com/api/docs/guides/image-generation",
                 "https://developers.openai.com/api/docs/models/gpt-image-2.5-flare"))
_DALL_E_RETIREMENT = dict(deprecated_on="2025-11-14", retired_on="2026-05-12", replacement="gpt-image-2")
_LIMITS["dall-e-2"] = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=1000, max_output_count=10,
    supported_sizes=("256x256", "512x512", "1024x1024"),
    **_DALL_E_RETIREMENT,
    notes="Supports edits + variations with image/mask input; shut down on 2026-05-12.",
    source_urls=("https://platform.openai.com/docs/api-reference/images/create", _OPENAI_DEPRECATIONS),
)
_LIMITS["dall-e-3"] = ModelLimits(
    modality="image", input_modalities=(_TEXT,),
    supports_image_to_image=False, max_prompt_chars=4000, max_output_count=1,
    supported_sizes=("1024x1024", "1792x1024", "1024x1792"),
    **_DALL_E_RETIREMENT,
    notes="Text-only (no image input/edit); returns revised_prompt; shut down on 2026-05-12.",
    source_urls=("https://platform.openai.com/docs/api-reference/images/create", _OPENAI_DEPRECATIONS),
)
# Sora 2: durations 4/8/12/16/20s; i2v via a single input_reference image.
# OpenAI announced the Sora 2 API shutdown on 2026-03-24; the Videos API and
# every Sora 2 model id were removed on 2026-09-24 (no successor was named).
_SORA_RETIREMENT = dict(
    deprecated_on="2026-03-24", retired_on="2026-09-24",
)
_SORA_SHUTDOWN_SOURCES = (_OPENAI_DEPRECATIONS,)
_LIMITS["sora-2"] = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE),
    supports_first_frame=True, supports_last_frame=False,
    supports_reference_video=False, supports_reference_audio=False,
    max_input_images=1, min_duration_seconds=4, max_duration_seconds=20,
    supported_sizes=("720x1280", "1280x720"),
    supports_audio_output=True, **_SORA_RETIREMENT,
    notes="Durations 4/8/12/16/20s (default 4); 720p only; synchronized audio. Removed from the API on 2026-09-24.",
    source_urls=("https://platform.openai.com/docs/guides/video-generation",
                 "https://developers.openai.com/cookbook/examples/sora/sora2_prompting_guide",
                 *_SORA_SHUTDOWN_SOURCES),
)
_LIMITS["sora-2-pro"] = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE),
    supports_first_frame=True, supports_last_frame=False,
    supports_reference_video=False, supports_reference_audio=False,
    max_input_images=1, min_duration_seconds=4, max_duration_seconds=20,
    supported_sizes=("720x1280", "1280x720", "1024x1792", "1792x1024",
                    "1080x1920", "1920x1080"),
    supports_audio_output=True, **_SORA_RETIREMENT,
    notes="Adds 1080p and 1024x1792/1792x1024 exports. Removed from the API on 2026-09-24.",
    source_urls=("https://platform.openai.com/docs/guides/video-generation",
                 "https://developers.openai.com/cookbook/examples/sora/sora2_prompting_guide",
                 *_SORA_SHUTDOWN_SOURCES),
)

# --------------------------------------------------------------------------- #
# Google (Imagen / Gemini-Flash-Image / Veo / Lyria)
# --------------------------------------------------------------------------- #
# The Gemini API and Vertex AI (Gemini Enterprise Agent Platform) serve the same ids; an id's lifecycle is the
# Gemini API's deprecations table unless only Vertex lists it (its model-versions table).
_GEMINI_DEPRECATIONS = "https://ai.google.dev/gemini-api/docs/deprecations"
_VERTEX_LIFECYCLE = "https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions"
_imagen = ModelLimits(
    modality="image", input_modalities=(_TEXT,),
    supports_image_to_image=False, max_prompt_tokens=480, max_output_count=4,
    aspect_ratios=("1:1", "3:4", "4:3", "9:16", "16:9"),
    notes="Text-only (English prompts); sampleCount 1-4.",
    source_urls=("https://ai.google.dev/gemini-api/docs/imagen",
                 "https://docs.cloud.google.com/vertex-ai/generative-ai/docs/image/generate-images"),
)
_LIMITS["imagen-4.0-generate-001"] = replace(_imagen,
    deprecated_on="2026-06-15", retired_on="2026-08-17", replacement="gemini-nano-banana-2.1",
    notes="Text-only; sampleCount 1-4. Shut down on the Gemini API on 2026-08-17 (Vertex: 2026-06-30).",
    source_urls=(_GEMINI_DEPRECATIONS, _VERTEX_LIFECYCLE))
_LIMITS["imagen-3.0-generate-001"] = replace(_imagen,
    retired_on="2026-06-30", replacement="gemini-2.5-flash-image",
    notes="Text-only; aspect ratios 1:1/3:4/4:3/9:16/16:9; 1K only. Vertex retired it on 2026-06-30.",
    source_urls=(_VERTEX_LIFECYCLE,))
_LIMITS["gemini-2.5-flash-image"] = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_tokens=65536,
    max_input_images=3, max_output_count=10, max_output_longest_side=1536,
    aspect_ratios=("1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"),
    retired_on="2027-03-15", replacement="gemini-3.1-flash-lite-image",
    notes="a.k.a. nano-banana; up to 3 input images, up to 10 output images. Shuts down on 2027-03-15.",
    source_urls=("https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash-image",
                 "https://ai.google.dev/gemini-api/docs/image-generation", _GEMINI_DEPRECATIONS),
)
# Gemini 3 image models ("Nano Banana"): up to 14 reference images per request; 131,072 input tokens.
_GEMINI_IMAGE_RATIOS = ("1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")
_GEMINI_IMAGE_EXTENDED_RATIOS = (*_GEMINI_IMAGE_RATIOS, "1:4", "4:1", "1:8", "8:1")
_gemini3_image = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_tokens=131072, max_input_images=14,
    aspect_ratios=_GEMINI_IMAGE_EXTENDED_RATIOS, supported_sizes=("1K", "2K", "4K"),
    notes="Nano Banana 2.1: up to 14 reference images (10 objects, 4 characters); 1K (default)/2K/4K, no 512px; "
          "1:4/4:1/1:8/8:1 ratios.",
    source_urls=("https://ai.google.dev/gemini-api/docs/models/gemini-nano-banana-2.1",
                 "https://ai.google.dev/gemini-api/docs/image-generation"),
)
_LIMITS["gemini-nano-banana-2.1"] = _gemini3_image
_LIMITS["gemini-3.1-flash-image"] = replace(_gemini3_image,
    supported_sizes=("0.5K", "1K", "2K", "4K"), deprecated_on="2026-10-06", replacement="gemini-nano-banana-2.1",
    notes="Nano Banana 2: up to 14 reference images (10 objects, 4 characters); 0.5K/1K (default)/2K/4K. "
          "Deprecated on 2026-10-06 in favour of gemini-nano-banana-2.1 (no shutdown date yet).",
    source_urls=("https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-image",
                 "https://ai.google.dev/gemini-api/docs/changelog", _GEMINI_DEPRECATIONS))
_LIMITS["gemini-3.1-flash-lite-image"] = replace(_gemini3_image,
    aspect_ratios=_GEMINI_IMAGE_RATIOS, supported_sizes=("1K",),
    notes="Nano Banana 2 Lite: low latency and cost; up to 14 reference images, 1K only; not optimized for many "
          "references or multi-turn editing.",
    source_urls=("https://ai.google.dev/gemini-api/docs/image-generation", _GEMINI_DEPRECATIONS))
_LIMITS["gemini-3-pro-image"] = replace(_gemini3_image,
    aspect_ratios=_GEMINI_IMAGE_RATIOS,
    notes="Nano Banana Pro: up to 14 reference images (6 objects, 5 characters, 3 styles); 1K (default)/2K/4K.",
    source_urls=("https://ai.google.dev/gemini-api/docs/image-generation", _GEMINI_DEPRECATIONS))
# Veo 2.0 / 3.0: the Gemini API announced the shutdown on 2026-06-15; both surfaces stopped serving them on
# 2026-06-30 (Vertex's upgrade: veo-3.1-generate-001).
_VEO_RETIREMENT = dict(deprecated_on="2026-06-15", retired_on="2026-06-30", replacement="veo-3.1-generate-001")
_LIMITS["veo-2.0-generate-001"] = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE),
    supports_first_frame=True, supports_last_frame=True,
    supports_reference_video=False, max_input_images=1, max_output_count=2,
    min_duration_seconds=5, max_duration_seconds=8,
    aspect_ratios=("16:9", "9:16"), supports_audio_output=False, **_VEO_RETIREMENT,
    notes="Silent (no audio); durations 5/6/8s; 720p only. Shut down on 2026-06-30.",
    source_urls=("https://ai.google.dev/gemini-api/docs/changelog", _GEMINI_DEPRECATIONS, _VERTEX_LIFECYCLE),
)
_LIMITS["veo-3.0-generate-001"] = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE),
    supports_first_frame=True, supports_last_frame=True,
    supports_reference_video=False, max_input_images=1, max_output_count=1,
    max_prompt_tokens=1024, min_duration_seconds=4, max_duration_seconds=8,
    aspect_ratios=("16:9", "9:16"), supports_audio_output=True, **_VEO_RETIREMENT,
    notes="Always generates audio; durations 4/6/8s; 720p/1080p; 1 video per request. Shut down on 2026-06-30.",
    source_urls=("https://ai.google.dev/gemini-api/docs/changelog", _GEMINI_DEPRECATIONS, _VERTEX_LIFECYCLE),
)
# The Veo 3.1 previews left the Gemini API on 2026-10-22 (replacement: gemini-omni-1.1-flash).
_veo31_preview = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE, _VIDEO),
    supports_first_frame=True, supports_last_frame=True,
    supports_reference_video=True, max_input_images=3, max_output_count=1,
    max_prompt_tokens=1024, min_duration_seconds=4, max_duration_seconds=8,
    aspect_ratios=("16:9", "9:16"), supports_audio_output=True,
    retired_on="2026-10-22", replacement="gemini-omni-1.1-flash",
    notes="Audio on; supports video extension + up to 3 reference images; 1 video per request. "
          "Shut down on 2026-10-22.",
    source_urls=("https://ai.google.dev/gemini-api/docs/video", _GEMINI_DEPRECATIONS),
)
_LIMITS["veo-3.1-generate-preview"] = _veo31_preview
_LIMITS["veo-3.1-fast-generate-preview"] = replace(_veo31_preview,
    notes="Faster Veo 3.1 preview. Shut down on 2026-10-22.")
_LIMITS["veo-3.1-lite-generate-preview"] = replace(_veo31_preview,
    input_modalities=(_TEXT, _IMAGE), supports_reference_video=False, max_input_images=1,
    notes="Lowest-cost Veo 3.1 preview (720p/1080p). Shut down on 2026-10-22.")
# Veo 3.1 GA (Vertex AI only): 4/6/8 s, 24 fps, up to 4 videos per prompt; retirement "2026-11-17 or later".
_veo31_ga = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE),
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True,
    supports_reference_video=False, max_input_images=3, max_output_count=4,
    min_duration_seconds=4, max_duration_seconds=8, max_fps=24,
    aspect_ratios=("16:9", "9:16"), supports_audio_output=True,
    notes="Vertex GA (us-central1): 4/6/8 s at 24 fps; 720p/1080p/4K; up to 4 videos per prompt; input images "
          "<= 20 MB; reference images only with 8 s. Retirement 2026-11-17 or later.",
    source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/veo/3-1-generate",
                 _VERTEX_LIFECYCLE),
)
_LIMITS["veo-3.1-generate-001"] = _veo31_ga
_LIMITS["veo-3.1-fast-generate-001"] = replace(_veo31_ga,
    notes="Vertex GA fast tier: 4/6/8 s at 24 fps; 720p/1080p; up to 4 videos per prompt; reference images "
          "only with 8 s. Retirement 2026-11-17 or later.")
_LIMITS["veo-3.1-lite-generate-001"] = replace(_veo31_ga,
    supports_last_frame=None, supports_reference_image=False, max_input_images=1,
    notes="Vertex preview (2026-04-02): 4/6/8 s at 24 fps; 720p/1080p; no reference images.")
# Gemini Omni Flash: video through the Interactions API (POST /v1beta/interactions), not generate_videos.
_omni_video = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE, _VIDEO),
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True,
    supports_reference_video=True, supports_reference_audio=False, supports_audio_output=True,
    supports_negative_prompt=False, max_input_images=10, max_output_count=1,
    min_duration_seconds=3, max_duration_seconds=10, max_fps=24,
    aspect_ratios=("16:9", "9:16"),
    notes="Interactions API; 3-10 s at 24 fps with sound described in the prompt; 360p/720p (default)/1080p/4k; "
          "first+last frame (two images), reference images, up to 3 reference videos of <= 3 s; videos to edit "
          "or extend <= 10 s. No audio input, negative prompt or system instructions.",
    source_urls=("https://ai.google.dev/gemini-api/docs/omni",
                 "https://ai.google.dev/gemini-api/docs/models/gemini-omni-flash"),
)
_LIMITS["gemini-omni-1.1-flash"] = _omni_video
_LIMITS["gemini-omni-1.1-flash-preview"] = replace(_omni_video,
    max_prompt_tokens=131072,
    notes="Vertex preview (global, 2026-08-27): 131,072 input tokens, 10 images and 3 videos per prompt. "
          + _omni_video.notes,
    source_urls=("https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/omni-1-1-flash",
                 "https://ai.google.dev/gemini-api/docs/omni"))
# Lyria (Interactions API): text plus images in, MP3 (or WAV) and the lyrics out. Single turn.
_lyria = ModelLimits(
    modality="music", input_modalities=(_TEXT, _IMAGE),
    max_prompt_tokens=131072, max_input_images=10, max_output_count=1,
    supports_lyrics=True, supports_reference_audio=False, supports_continuation_audio=False,
    supported_sample_rates=(44100,),
    notes="Full-length songs whose length follows the prompt; up to 10 images; MP3 by default or WAV, 44.1 kHz "
          "stereo; lyrics in the prompt. Single-turn (no reference/continuation audio).",
    source_urls=("https://ai.google.dev/gemini-api/docs/music-generation",
                 "https://ai.google.dev/gemini-api/docs/models/lyria-3.5"),
)
_LIMITS["lyria-3.5"] = _lyria
_LIMITS["lyria-3-pro-preview"] = replace(_lyria,
    max_duration_seconds=184, supported_sample_rates=(), replacement="lyria-3.5",
    notes="Previous generation (preview, 2026-03-25): full songs up to 184 s; MP3. Single-turn.",
    source_urls=("https://ai.google.dev/gemini-api/docs/models/lyria-3-pro-preview",
                 "https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/lyria/lyria-3"))
_LIMITS["lyria-3-clip-preview"] = replace(_lyria,
    min_duration_seconds=30, max_duration_seconds=30, supported_sample_rates=(),
    notes="Preview (2026-03-25): 30-second clips; MP3. Single-turn.",
    source_urls=("https://ai.google.dev/gemini-api/docs/models/lyria-3-clip-preview",
                 "https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/lyria/lyria-3"))

# --------------------------------------------------------------------------- #
# xAI (Grok Imagine)
# --------------------------------------------------------------------------- #
_xai_img = ModelLimits(
    modality="image", input_modalities=(_TEXT,),
    supports_image_to_image=False, max_output_count=10,
    aspect_ratios=("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "2:1",
                   "1:2", "19.5:9", "9:19.5", "20:9", "9:20", "auto"),
    notes="Resolution 1K or 2K (~2048px); output as url or base64.",
    source_urls=("https://docs.x.ai/developers/model-capabilities/images/generation",
                 "https://docs.x.ai/developers/models/grok-imagine-image"),
)
_LIMITS["grok-imagine-image"] = _xai_img
_LIMITS["grok-imagine-image-2.0"] = replace(_xai_img,
    aspect_ratios=(*_xai_img.aspect_ratios[:-1], "21:9", "5:2", "auto"),
    notes="Recommended xAI image model: resolution 1k (default)/2k; quality low/medium/auto (extra); n 1-10; "
          "the edits endpoint takes up to five source images (this adapter calls generations only).",
    source_urls=("https://docs.x.ai/developers/model-capabilities/images/generation",
                 "https://docs.x.ai/developers/models/grok-imagine-image-2.0"))
# grok-imagine-image-pro was retired on 2026-05-15 (its slug now redirects); grok-imagine-image-quality's 60-day
# notice began on 2026-09-02 and it retires on 2026-11-02, after which the slug is served by 2.0 at low quality.
_LIMITS["grok-imagine-image-pro"] = replace(_xai_img,
    retired_on="2026-05-15", replacement="grok-imagine-image-2.0",
    notes="Retired on 2026-05-15; the slug is an alias of grok-imagine-image-quality.",
    source_urls=("https://docs.x.ai/developers/migration/may-15-retirement",
                 "https://docs.x.ai/developers/models/grok-imagine-image-pro"))
_LIMITS["grok-imagine-image-quality"] = replace(_xai_img,
    deprecated_on="2026-09-02", retired_on="2026-11-02", replacement="grok-imagine-image-2.0",
    notes="Quality tier; resolution 1K/2K; output as url or base64. Retires on 2026-11-02.",
    source_urls=("https://docs.x.ai/developers/migration/imagine-image-quality-nov-2",
                 "https://docs.x.ai/developers/models/grok-imagine-image-pro"))
_XAI_VIDEO_RATIOS = ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "21:9", "5:2")
_LIMITS["grok-imagine-video"] = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE, _VIDEO),
    supports_first_frame=True, supports_last_frame=None, supports_reference_image=True,
    supports_reference_video=None, max_input_images=7, min_duration_seconds=1, max_duration_seconds=15,
    aspect_ratios=_XAI_VIDEO_RATIOS, supports_audio_output=True,
    notes="Resolution 480p (default)/720p; i2v via image param; up to 7 reference images (reference-to-video "
          "<= 10 s, not combined with image); edits keep the input's length (<= 8.7 s). Sound by default.",
    source_urls=("https://docs.x.ai/developers/model-capabilities/video/generation",
                 "https://docs.x.ai/developers/model-capabilities/video/reference-to-video"),
)
_xai_video_15 = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE),
    supports_first_frame=True, supports_reference_image=True, supports_reference_audio=False,
    max_input_images=14, min_duration_seconds=1, max_duration_seconds=15,
    aspect_ratios=_XAI_VIDEO_RATIOS, supports_audio_output=True,
    notes="Native 1080p text/image-to-video (reference-to-video up to 720p); up to 14 reference images and 4 "
          "keyframes; lip-synced speech, up to 3 preset voices via reference_audios (extra).",
    source_urls=("https://docs.x.ai/developers/model-capabilities/video/generation",
                 "https://docs.x.ai/developers/model-capabilities/video/reference-to-video",
                 "https://docs.x.ai/developers/models/grok-imagine-video-1.5"),
)
_LIMITS["grok-imagine-video-1.5"] = _xai_video_15
_LIMITS["grok-imagine-video-1.5-preview"] = replace(_xai_video_15,
    notes="Alias of grok-imagine-video-1.5. " + _xai_video_15.notes)
_LIMITS["grok-imagine-video-1.5-lite"] = replace(_xai_video_15,
    supports_reference_image=False, max_input_images=1,
    notes="Text/image-to-video; 1080p by upscaling 720p; lip-synced speech; no reference-to-video.",
    source_urls=("https://docs.x.ai/developers/model-capabilities/video/generation",
                 "https://docs.x.ai/developers/models/grok-imagine-video-1.5-lite"))

# --------------------------------------------------------------------------- #
# Stability (SD3.5 / SDXL / Stable-Image / Stable-Video)
# --------------------------------------------------------------------------- #
_sd35 = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=10000,
    aspect_ratios=("16:9", "1:1", "21:9", "2:3", "3:2", "4:5", "5:4", "9:16", "9:21"),
    notes="Supports negative_prompt (max 10000 chars); 1MP output (default 1024x1024).",
    source_urls=("https://platform.stability.ai/docs/api-reference",
                 "https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-diffusion-3-5-large.html"),
)
_LIMITS["sd3.5-large"] = _sd35
_LIMITS["sd3.5-medium"] = replace(_sd35,
    notes="Same endpoint/params as sd3.5-large; 1MP output.")
_LIMITS["sd3.5-large-turbo"] = replace(_sd35,
    notes="Distilled SD3.5 Large (4 steps) on the same endpoint; 1MP output.",
    source_urls=("https://docs.stability.ai/api-reference/generate/stable-diffusion-35",))
_LIMITS["sd3.5-flash"] = replace(_sd35,
    notes="Fastest SD3.5 model on the same endpoint (image-to-image works best at strength 0.94-0.97).",
    source_urls=("https://docs.stability.ai/api-reference/generate/stable-diffusion-35",))
_LIMITS["sdxl"] = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=10000,
    supported_sizes=("1024x1024", "1152x896", "896x1152", "1216x832",
                    "1344x768", "768x1344", "1536x640", "640x1536"),
    notes="Legacy v1 API; image-to-image via strength 0-1; cfg_scale 0-35.",
    source_urls=("https://platform.stability.ai/docs/api-reference",
                 "https://platform.stability.ai/pricing"),
)
_LIMITS["stable-image-core"] = ModelLimits(
    modality="image", input_modalities=(_TEXT,),
    supports_image_to_image=False, max_prompt_chars=10000,
    aspect_ratios=("16:9", "1:1", "21:9", "2:3", "3:2", "4:5", "5:4", "9:16", "9:21"),
    notes="Supports negative_prompt (max 10000 chars); output 1MP.",
    source_urls=("https://platform.stability.ai/docs/api-reference",
                 "https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-diffusion-stable-image-core-text-image-request-response.html"),
)
_LIMITS["stable-image-ultra"] = ModelLimits(
    modality="image", input_modalities=(_TEXT,),
    supports_image_to_image=False, max_prompt_chars=10000,
    aspect_ratios=("16:9", "1:1", "21:9", "2:3", "3:2", "4:5", "5:4", "9:16", "9:21"),
    notes="Powered by SD3.5 Large; output 1MP (1024x1024). The upstream also takes an image for image-to-image; "
          "this adapter sends text only.",
    source_urls=("https://docs.stability.ai/api-reference/generate/stable-image-ultra",
                 "https://platform.stability.ai/pricing"),
)
# Stability stopped serving the Stable Video Diffusion API on 2025-07-24 (no API replacement).
_svd = ModelLimits(
    modality="video", input_modalities=(_IMAGE,),
    supports_first_frame=True, max_fps=25, supports_audio_output=False,
    deprecated_on="2025-07-24", retired_on="2025-07-24",
    notes="Image-to-video only (init_image required, no text-to-video); silent; motion_bucket_id 1-255. "
          "The API was discontinued on 2025-07-24.",
    source_urls=("https://docs.stability.ai/release-notes",
                 "https://docs.api.nvidia.com/nim/reference/stabilityai-stable-video-diffusion"),
)
_LIMITS["stable-video-1-1"] = replace(_svd, notes="i2v only; native 1024x576; ~25 frames (~2s). " + _svd.notes)
_LIMITS["stable-video-1-0"] = replace(_svd, notes="i2v only; native 576x1024; superseded by 1.1. " + _svd.notes)
_LIMITS["stable-video-diffusion"] = _svd

# --------------------------------------------------------------------------- #
# FLUX-2 (runapi) — text-to-image vs remix (i2i)
# --------------------------------------------------------------------------- #
_flux_t2i = ModelLimits(
    modality="image", input_modalities=(_TEXT,),
    supports_image_to_image=False,
    notes="Width/height min 64 each, output up to 4MP; output_format jpeg/png/webp.",
    source_urls=("https://docs.bfl.ml/flux_2/flux2_overview",
                 "https://docs.bfl.ml/api-reference"),
)
_LIMITS["flux-2-flex-text-to-image"] = _flux_t2i
_LIMITS["flux-2-max-text-to-image"] = _flux_t2i
_LIMITS["flux-2-pro-text-to-image"] = _flux_t2i
_flux_remix = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_input_images=8,
    notes="Remix via input_image_1..8; output up to 4MP.",
    source_urls=("https://docs.bfl.ml/flux_2/flux2_overview",
                 "https://docs.bfl.ml/api-reference"),
)
_LIMITS["flux-2-flex-remix-image"] = _flux_remix
_LIMITS["flux-2-max-remix-image"] = _flux_remix
_LIMITS["flux-2-pro-remix-image"] = _flux_remix

# --------------------------------------------------------------------------- #
# Volcengine Ark (Seedream image / Seedance video)
# --------------------------------------------------------------------------- #
# Lifecycle: Ark's model-deprecation notice (docs/82379/1350667). deprecated_on is the batch's notification
# date, retired_on its EOS (service offline) date; generation models are shut down, not migrated.
# Models, limits and parameters checked against the model list, the image and video APIs and the Seedream / Seedance
# guides on 2026-11-28.
_ARK_MODELS = "https://docs.volcengine.com/docs/82379/1330310"
_ARK_DEPRECATIONS = "https://docs.volcengine.com/docs/82379/1350667"
_ARK_IMAGE_API = "https://docs.volcengine.com/docs/82379/1541523"
_ARK_IMAGE_GUIDE = "https://docs.volcengine.com/docs/82379/2742760"
_ARK_VIDEO_API = "https://docs.volcengine.com/docs/82379/1520757"
_ARK_SEEDANCE2 = "https://docs.volcengine.com/docs/82379/2291680"
_ARK_SEEDANCE25 = "https://docs.volcengine.com/docs/82379/2607688"
_LIMITS["doubao-seedream-3-0-t2i-250415"] = ModelLimits(
    modality="image", input_modalities=(_TEXT,),
    supports_image_to_image=False,
    supported_sizes=("512x512", "1024x1024", "2048x2048"),
    deprecated_on="2026-04-03", retired_on="2026-05-11", replacement="doubao-seedream-5-0-pro-260628",
    notes="T2I only; size explicit W*H, sides in [512, 2048]; default 1024x1024. Offline since 2026-05-11.",
    source_urls=("https://docs.volcengine.com/docs/6492/2172373", _ARK_DEPRECATIONS),
)
# Seedream sizes are a tier or WxH bounded by total pixels at a ratio of 1/16-16, so the longest side is the one a
# 16:1 image of the most pixels has: 16384x1024 (4.0), 11520x720 (5.5), 8595x538 (5.0). None of 4.0-5.5 takes seed
# or guidance_scale (Seedream 3.0 parameters); background and layer_decomposition_options are not Ark SDK arguments,
# so they go in extra.extra_body.
# Seedream 4.0: the only Seedream with group output (references + images <= 15) and streaming; JPEG only.
_seedream4 = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_input_images=14, max_output_longest_side=16384,
    supported_sizes=("1K", "2K", "4K", "1024x1024", "1280x720", "2048x2048", "4096x4096"),
    notes="T2I + single/multi-ref image edit (up to 14 reference images) and group output (references + images "
          "<= 15); 1K/2K/4K (4K is 5504x3040 at 16:9) or WxH with 921,600-16,777,216 px and ratio 1/16-16, default "
          "2048x2048; JPEG only; streaming; prompt optimization standard or fast.",
    source_urls=(_ARK_IMAGE_API, _ARK_IMAGE_GUIDE, _ARK_MODELS),
)
_LIMITS["doubao-seedream-4-0-260415"] = _seedream4
# The same model under the dated id the deprecation notice names as Seedream 4.0's migration target.
_LIMITS["doubao-seedream-4-0-20260415"] = replace(_seedream4,
    notes="Alias of doubao-seedream-4-0-260415. " + _seedream4.notes)
_LIMITS["doubao-seedream-4-0-250828"] = replace(_seedream4,
    deprecated_on="2026-09-22", retired_on="2026-11-24", replacement="doubao-seedream-4-0-260415",
    notes="Offline since 2026-11-24 (migration target doubao-seedream-4-0-260415, alias "
          "doubao-seedream-4-0-20260415). " + _seedream4.notes,
    source_urls=(_ARK_IMAGE_API, _ARK_DEPRECATIONS))
# Seedream 5.x: one image per request (no group output or streaming), up to 10 reference images, interactive edit
# (points, boxes, arrows) and layer decomposition.
_seedream5 = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_input_images=10, max_output_count=1, max_output_longest_side=8595,
    supported_sizes=("1K", "1.5K", "2K"),
    notes="T2I, single-image and multi-reference (up to 10) editing; one image per request; size 1K/1.5K/2K "
          "(default 2K) or WxH with 921,600-4,624,220 px and ratio 1/16-16; JPEG (default) or PNG; interactive "
          "edit; layer_decomposition (1 base image + up to 16 layers) via extra; a transparent background only "
          "for an edit of one PNG that has alpha (background in extra.extra_body).",
    source_urls=(_ARK_IMAGE_API, _ARK_IMAGE_GUIDE, _ARK_MODELS),
)
_LIMITS["doubao-seedream-5-0-pro-260628"] = _seedream5
_LIMITS["doubao-seedream-5-0-flash-260915"] = replace(_seedream5,
    notes="Faster Seedream 5.0 tier with pro's capabilities (prompt optimization standard only). "
          + _seedream5.notes)
_LIMITS["doubao-seedream-5-5-261028"] = replace(_seedream5,
    max_output_longest_side=11520,
    notes="Multi-turn editing that keeps unedited pixels; T2I, single-image and multi-reference (up to 10) "
          "editing; one image per request; size 1K/1.5K/2K (default 2K) or WxH with 921,600-8,294,400 px and ratio "
          "1/16-16 (3840x2160 at 16:9); PNG (default) or JPEG; native RGBA from text or up to 10 references "
          "(background auto/transparent/opaque in extra.extra_body); layer_decomposition (1 base image + up to 99 "
          "layers, max_images 2-100, rich-text OCR) via extra.",
    source_urls=(_ARK_IMAGE_API, "https://docs.volcengine.com/docs/82379/2833740", _ARK_MODELS))
# The ctaigw aggregator serves Seedream 5.5 as doubao-seedream-5.5: the same model under the aggregator's name.
_LIMITS["doubao-seedream-5.5"] = replace(_LIMITS["doubao-seedream-5-5-261028"],
    notes="The ctaigw aggregator's name for doubao-seedream-5-5-261028. "
          + _LIMITS["doubao-seedream-5-5-261028"].notes)
_ARK_VIDEO_RATIOS = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "adaptive")
# Seedance 1.0 renders silent video (generate_audio is a Seedance 2.x parameter).
_seedance1 = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE),
    supports_first_frame=True, supports_last_frame=True,
    supports_reference_video=False, supports_audio_output=False,
    min_duration_seconds=2, max_duration_seconds=12,
    aspect_ratios=_ARK_VIDEO_RATIOS,
    notes="Silent; 24 fps, mp4; duration 2-12s, default 5s; 480p/720p/1080p, default 1080p.",
    source_urls=(_ARK_VIDEO_API, _ARK_MODELS),
)
_LIMITS["doubao-seedance-1-0-pro-250528"] = replace(_seedance1,
    deprecated_on="2026-09-22", retired_on="2026-11-24", replacement="doubao-seedance-2-0-mini-260615",
    notes=_seedance1.notes + " Offline since 2026-11-24.",
    source_urls=(_ARK_VIDEO_API, _ARK_DEPRECATIONS))
_LIMITS["doubao-seedance-1-0-lite-i2v-250428"] = replace(_seedance1,
    max_input_images=4, deprecated_on="2026-04-03", retired_on="2026-05-11",
    replacement="doubao-seedance-2-0-fast-260128",
    notes="I2V only (first frame, first+last frame, reference images up to 4); 1080p unsupported in "
          "reference-image mode. Offline since 2026-05-11.",
    source_urls=(_ARK_DEPRECATIONS,))
# Seedance 2.x: one omni model per tier; first frame, first+last frame and multimodal references are three
# mutually exclusive modes, so the adapter keeps the frames and drops the references. The longest side is the 21:9
# frame of the top tier in the video API's pixel tables: 4398x1886 at 4k, 1470x630 at 720p. No seed, camera_fixed
# or frames: those are Seedance 1.0 parameters.
_seedance2 = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE, _VIDEO, _AUDIO),
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True,
    supports_reference_video=True, supports_reference_audio=True, supports_audio_output=True,
    exclusive_frames_and_references=True, max_input_images=9,
    min_duration_seconds=4, max_duration_seconds=15, max_fps=24, max_output_longest_side=4398,
    aspect_ratios=_ARK_VIDEO_RATIOS, supported_sizes=("480p", "720p", "1080p", "4k"),
    notes="Omni (T2V/I2V/r2v/edit/extend) with generated audio; references: 9 images, 3 videos and 3 audio clips "
          "(2-15 s each, 15 s in total; audio needs an image or video). 4-15 s or -1 (model chooses); 4k is 10-bit.",
    source_urls=(_ARK_VIDEO_API, _ARK_SEEDANCE2, _ARK_MODELS),
)
_LIMITS["doubao-seedance-2-0-260128"] = _seedance2
_LIMITS["doubao-seedance-2-0-fast-260128"] = replace(_seedance2,
    supported_sizes=("480p", "720p"), max_output_longest_side=1470,
    notes="Faster Seedance 2.0 tier; 480p/720p. " + _seedance2.notes)
_LIMITS["doubao-seedance-2-0-mini-260615"] = replace(_seedance2,
    supported_sizes=("480p", "720p"), max_output_longest_side=1470,
    notes="Lowest-cost Seedance 2.0 tier; 480p/720p. " + _seedance2.notes)
# Seedance 2.5 series: a first frame (and an edit or extension) keeps its input's ratio, and any ratio but adaptive
# fails the task, so the adapter sends no ratio with a frame.
_seedance25 = replace(_seedance2,
    max_input_images=30, max_duration_seconds=30,
    notes="Omni with generated audio; 4-30 s or -1; references: 30 images, 10 videos and 10 audio clips (2-30 s "
          "each, 30 s in total; audio alone works); 1080p and 4k are 10-bit H.265; mp4 or mov; draft (480p preview) "
          "mode. First-frame, edit and extend tasks keep the input's ratio (ratio adaptive; an edit also keeps its "
          "duration, -1).",
    source_urls=(_ARK_VIDEO_API, _ARK_SEEDANCE25, _ARK_MODELS))
_LIMITS["doubao-seedance-2-5-260628"] = _seedance25
_LIMITS["doubao-seedance-2-5-flash-261115"] = replace(_seedance25,
    max_input_images=10, supported_sizes=("480p", "720p"), max_output_longest_side=1470,
    notes="Faster Seedance 2.5 tier: 480p/720p; 4-30 s or -1; references: 10 images, 5 videos and 5 audio clips "
          "(2-30 s each, 30 s in total; audio alone works); mp4 or mov; no draft mode. First-frame, edit and extend "
          "tasks keep the input's ratio (ratio adaptive; an edit also keeps its duration, -1).")

# --------------------------------------------------------------------------- #
# Alibaba DashScope (Wanx / Qwen-Image / Wan2.x image + Wan2.1 video)
# --------------------------------------------------------------------------- #
_wanx21 = ModelLimits(
    modality="image", input_modalities=(_TEXT,),
    supports_image_to_image=False, max_prompt_chars=500, max_output_count=4,
    supported_sizes=("512x512", "1024x1024", "1440x1440"), max_output_longest_side=1440,
    notes="T2I only; size W*H, each side [512,1440], default 1024x1024.",
    source_urls=("https://help.aliyun.com/zh/model-studio/text-to-image-v2-api-reference",
                 "https://help.aliyun.com/en/model-studio/image-model"),
)
_LIMITS["wanx2.1-t2i-turbo"] = _wanx21
_LIMITS["wanx2.1-t2i-plus"] = replace(_wanx21, notes="T2I only (Wan 2.1 Pro); each side [512,1440].")
_LIMITS["wan2.2-t2i-flash"] = replace(_wanx21, notes="T2I only (Wan 2.2 Flash); each side [512,1440].")
_LIMITS["wan2.2-t2i-plus"] = replace(_wanx21, notes="T2I only (Wan 2.2 Plus); each side [512,1440].")
# Wan 2.5+ T2I: total pixels 1280*1280-1440*1440 at ratio 1:4-4:1, so the long side reaches 2880 (e.g. 768*2700).
_LIMITS["wan2.5-t2i-preview"] = replace(_wanx21,
    max_prompt_chars=2000, supported_sizes=("1280x1280", "1440x1440"), max_output_longest_side=2880,
    notes="T2I only; size W*H with total pixels 1280*1280-1440*1440 and ratio 1:4-4:1; default 1280*1280.")
_LIMITS["wan2.6-t2i"] = replace(_wanx21,
    max_prompt_chars=2100, max_output_longest_side=2880,
    supported_sizes=("1280x1280", "1104x1472", "1472x1104", "960x1696", "1696x960"),
    notes="T2I on the messages-shaped generation surface; size W*H with total pixels 1280*1280-1440*1440 and "
          "ratio 1:4-4:1; default 1280*1280; n 1-4.")
_qwen_image = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    # An edit takes at most three input images: a fourth answers 400 (ai.ctaigw.cn, November 2026)
    supports_image_to_image=True, max_input_images=3, max_output_count=6, max_output_longest_side=2688,
    supported_sizes=("512x512", "1024x1024", "2048x2048", "2688x1536",
                    "1536x2688", "2368x1728", "1728x2368"),
    notes="T2I + image editing; messages-shaped multimodal input; default 2048x2048.",
    source_urls=("https://help.aliyun.com/en/model-studio/qwen-image-api",
                 "https://help.aliyun.com/en/model-studio/image-model"),
)
_LIMITS["qwen-image-2.0-pro"] = _qwen_image
_LIMITS["qwen-image-2.0"] = replace(_qwen_image, notes="Faster Qwen-Image 2.0 tier. " + _qwen_image.notes)
_LIMITS["qwen-image-3.0-pro"] = replace(_qwen_image,
    max_prompt_tokens=4500,
    notes="Flagship Qwen-Image: dense layouts, fine print, multilingual typefaces; up to 4.5k input tokens. "
          + _qwen_image.notes)
_LIMITS["qwen-image-3.0"] = replace(_qwen_image, notes="Faster Qwen-Image 3.0 tier. " + _qwen_image.notes)
_LIMITS["wan2.7-image-pro"] = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=5000, max_output_count=4,
    max_input_images=9, max_output_longest_side=4096,
    notes="Messages-shaped T2I + editing; up to 9 input images; 4096x4096 text-to-image, 2048x2048 editing.",
    source_urls=("https://help.aliyun.com/en/model-studio/image-model",
                 "https://help.aliyun.com/en/model-studio/wan-image-edit"),
)
_LIMITS["wan2.7-image"] = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=5000, max_output_count=4,
    max_input_images=9, max_output_longest_side=2048,
    notes="Messages-shaped T2I + editing; up to 9 input images; image sides [240, 8000].",
    source_urls=("https://help.aliyun.com/en/model-studio/wan-image-edit",
                 "https://help.aliyun.com/en/model-studio/image-model"),
)
_LIMITS["wan2.6-image"] = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE),
    supports_image_to_image=True, max_prompt_chars=2000, max_output_count=4,
    max_output_longest_side=2048,
    notes="Messages-shaped T2I + editing; accepts 1-4 input images; total pixels up to 2048x2048 (1K/2K tiers); sides [240, 8000].",
    source_urls=("https://help.aliyun.com/en/model-studio/wan-image-edit",
                 "https://help.aliyun.com/en/model-studio/image-model"),
)
# Text-to-video, legacy protocol (Wan 2.6 and earlier): an exact size W*H from the model's list.
_WAN_T2V_LEGACY = "https://www.alibabacloud.com/help/en/model-studio/legacy-wan-text-to-video-api-reference"
_wanx21_t2v = ModelLimits(
    modality="video", input_modalities=(_TEXT,),
    max_prompt_chars=800, max_duration_seconds=5, supports_audio_output=False,
    notes="T2V, silent; 5s fixed, 30 fps, MP4 (H.264).",
    source_urls=("https://help.aliyun.com/en/model-studio/video-generate-edit-model", _WAN_T2V_LEGACY),
)
_LIMITS["wanx2.1-t2v-turbo"] = replace(_wanx21_t2v, supported_sizes=("480P", "720P"))
_LIMITS["wanx2.1-t2v-plus"] = replace(_wanx21_t2v, supported_sizes=("720P",))
_LIMITS["wan2.2-t2v-plus"] = replace(_wanx21_t2v,
    supported_sizes=("832x480", "480x832", "624x624", "1920x1080", "1080x1920", "1440x1440", "1632x1248",
                     "1248x1632"),
    notes="T2V, silent; 5s fixed; 480P or 1080P sizes (default 1920*1080); 30 fps, MP4.")
_LIMITS["wan2.5-t2v-preview"] = replace(_wanx21_t2v,
    max_prompt_chars=1500, min_duration_seconds=5, max_duration_seconds=10, supports_audio_output=True,
    supported_sizes=("832x480", "480x832", "624x624", "1280x720", "720x1280", "960x960", "1088x832",
                     "832x1088", "1920x1080", "1080x1920", "1440x1440", "1632x1248", "1248x1632"),
    notes="T2V with generated audio (or input.audio_url); 5 or 10 s; 480P/720P/1080P sizes; 30 fps, MP4.")
_LIMITS["wan2.6-t2v"] = replace(_wanx21_t2v,
    max_prompt_chars=1500, min_duration_seconds=2, max_duration_seconds=15, supports_audio_output=True,
    supported_sizes=("1280x720", "720x1280", "960x960", "1088x832", "832x1088", "1920x1080", "1080x1920",
                     "1440x1440", "1632x1248", "1248x1632"),
    notes="T2V with generated audio (or input.audio_url); 2-15 s; 720P/1080P sizes (default 1920*1080); "
          "multi-shot via shot_type=multi with prompt_extend; 30 fps, MP4.")
_LIMITS["wan2.7-t2v"] = ModelLimits(
    modality="video", input_modalities=(_TEXT,),
    max_prompt_chars=5000, min_duration_seconds=2, max_duration_seconds=15, supports_audio_output=True,
    supported_sizes=("720P", "1080P"), aspect_ratios=("16:9", "9:16", "1:1", "4:3", "3:4"),
    notes="T2V with generated audio (or input.audio_url, 2-30 s); resolution 720P/1080P (default) and ratio "
          "instead of size; 2-15 s; multi-shot from the prompt; 30 fps, MP4.",
    source_urls=("https://help.aliyun.com/en/model-studio/text-to-video-api-reference",
                 "https://help.aliyun.com/en/model-studio/video-generate-edit-model"),
)
# Image-to-video: the first frame as img_url and a resolution tier (no size or ratio: the output follows the image).
_WAN_I2V = "https://help.aliyun.com/en/model-studio/image-to-video-api-reference"
_wanx21_i2v = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE),
    supports_first_frame=True, supports_last_frame=False, max_input_images=1,
    max_prompt_chars=800, min_duration_seconds=3, max_duration_seconds=5,
    supports_audio_output=False,
    notes="I2V (first-frame image via img_url), silent; 3-5 s; resolution 480P/720P (default 720P); 30 fps, MP4.",
    source_urls=("https://help.aliyun.com/en/model-studio/video-generate-edit-model", _WAN_I2V),
)
_LIMITS["wanx2.1-i2v-turbo"] = replace(_wanx21_i2v, supported_sizes=("480P", "720P"))
_LIMITS["wanx2.1-i2v-plus"] = replace(_wanx21_i2v, supported_sizes=("720P",),
    min_duration_seconds=5,
    notes="I2V (first-frame image via img_url), silent; duration fixed at 5s (not the turbo's 3-5s); 30 fps, MP4.",
)
_LIMITS["wan2.2-i2v-flash"] = replace(_wanx21_i2v, supported_sizes=("480P", "720P", "1080P"),
    min_duration_seconds=5,
    notes="I2V, silent; 5 s; resolution 480P/720P (default)/1080P; 30 fps, MP4.")
_LIMITS["wan2.2-i2v-plus"] = replace(_wanx21_i2v, supported_sizes=("480P", "1080P"),
    min_duration_seconds=5,
    notes="I2V, silent; 5 s; resolution 480P/1080P (default); 30 fps, MP4.")
_LIMITS["wan2.5-i2v-preview"] = replace(_wanx21_i2v, supported_sizes=("480P", "720P", "1080P"),
    max_prompt_chars=1500, min_duration_seconds=5, max_duration_seconds=10, supports_audio_output=True,
    notes="I2V with generated audio (or input.audio_url); 5 or 10 s; resolution 480P/720P/1080P (default).")
_LIMITS["wan2.6-i2v"] = replace(_wanx21_i2v, supported_sizes=("720P", "1080P"),
    max_prompt_chars=1500, min_duration_seconds=2, max_duration_seconds=15, supports_audio_output=True,
    notes="I2V with generated audio (or input.audio_url); 2-15 s; resolution 720P/1080P (default); "
          "multi-shot via shot_type.")
_LIMITS["wan2.6-i2v-flash"] = replace(_LIMITS["wan2.6-i2v"],
    notes="Faster Wan 2.6 I2V; parameters.audio=false renders silent video. 2-15 s; resolution 720P/1080P.")

_wan3_video = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE, _VIDEO, _AUDIO),
    max_prompt_chars=20000, max_input_images=10,
    min_duration_seconds=2, max_duration_seconds=30, max_fps=30,
    supported_sizes=("480P", "720P", "1080P"),
    aspect_ratios=("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"),
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True,
    supports_reference_video=True, supports_reference_audio=True, supports_audio_output=True,
    exclusive_frames_and_references=True, supports_negative_prompt=False,
    # The prompt sets the shots: "Shot N [start-end s]: ..." segments of 2-5 s each; the guide's examples run up to
    # eight shots in 25-30 s.
    max_shots=8,
    notes=(
        "Native media body (input.media: first_frame | last_frame | up to 10 reference_image, 5 reference_video and "
        "5 reference_audio, the reference clips at most 15 s together). A first or last frame cannot be combined with "
        "references. Duration 2-30 s (-1: the model chooses); 30 fps MP4 with sound unless audio=false. No negative "
        "prompt: write exclusions in the prompt. prompt_extend (on by default) rewrites the prompt."
    ),
    source_urls=(
        "https://www.alibabacloud.com/help/en/model-studio/wan3-video-generation-api-reference",
        "https://www.alibabacloud.com/help/en/model-studio/wan3-video-generation-prompt-guide",
    ),
)
_LIMITS["wan3.0-video"] = _wan3_video
_LIMITS["wan3.0-video-prime"] = replace(
    _wan3_video, notes="High-speed Wan 3.0 with the standard model's capabilities. " + _wan3_video.notes,
)
# wan2.7-i2v (native input.media): first_frame, first+last frame, optional driving_audio for lip-sync and timing.
_LIMITS["wan2.7-i2v"] = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE, _AUDIO),
    max_prompt_chars=5000, max_input_images=2, min_duration_seconds=2, max_duration_seconds=15,
    supported_sizes=("720P", "1080P"),
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=False,
    supports_reference_video=False, supports_reference_audio=True, supports_audio_output=True,
    notes="First frame or first+last frame, plus an optional driving audio (wav/mp3, 2-30 s) that drives lip-sync "
          "and timing (otherwise the model adds music or effects); resolution 720P/1080P (default), the ratio "
          "follows the frame; 2-15 s; negative prompt up to 500 chars; MP4.",
    source_urls=("https://www.alibabacloud.com/help/en/model-studio/image-to-video-general-api-reference",
                 "https://help.aliyun.com/en/model-studio/video-generate-edit-model"),
)
# HappyHorse 1.1 (native input.media): one model per mode; 3-15 s at 24 fps with sound; watermark on by default.
_HAPPYHORSE = "https://www.alibabacloud.com/help/en/model-studio/happyhorse-api-reference/"
_happyhorse = ModelLimits(
    modality="video", input_modalities=(_TEXT,),
    max_prompt_chars=5000, min_duration_seconds=3, max_duration_seconds=15, max_fps=24,
    supported_sizes=("480P", "720P", "1080P"),
    aspect_ratios=("16:9", "9:16", "1:1", "4:3", "3:4", "4:5", "5:4", "9:21", "21:9"),
    supports_audio_output=True,
    notes="Text-to-video; 480P/720P/1080P (default); 3-15 s; prompts up to 5000 characters (2500 Chinese); "
          "the 'Happy Horse' watermark is on unless watermark=false.",
    source_urls=("https://www.alibabacloud.com/help/en/model-studio/happyhorse-text-to-video-api-reference",
                 _HAPPYHORSE),
)
_LIMITS["happyhorse-1.1-t2v"] = _happyhorse
_LIMITS["happyhorse-1.1-i2v"] = replace(_happyhorse,
    input_modalities=(_TEXT, _IMAGE), supports_first_frame=True, supports_last_frame=False,
    supports_reference_image=False, max_input_images=1, aspect_ratios=(),
    notes="Image-to-video from exactly one first frame (ratio 1:2.5-2.5:1; the output keeps it); "
          "480P/720P/1080P; 3-15 s; watermark on by default.",
    source_urls=("https://www.alibabacloud.com/help/en/model-studio/happyhorse-image-to-video-api-reference",
                 _HAPPYHORSE))
_LIMITS["happyhorse-1.1-r2v"] = replace(_happyhorse,
    input_modalities=(_TEXT, _IMAGE), supports_reference_image=True, supports_first_frame=False,
    supports_last_frame=False, max_input_images=9,
    notes="Reference-to-video from 1-9 reference images cited in the prompt as [Image N] (shorter edge >= 400 px); "
          "480P/720P/1080P; 3-15 s; watermark on by default.",
    source_urls=("https://www.alibabacloud.com/help/en/model-studio/happyhorse-reference-to-video-api-reference",
                 _HAPPYHORSE))
# HappyWan (released 2026-12-07 in every region): the all-in-one model after Wan 3.0 and HappyHorse, on the Wan 3.x
# native body with more room. 1080P 21:9 (2206x946) is its widest output.
_HAPPYWAN = "https://www.alibabacloud.com/help/en/model-studio/happywan-video-generation-api-reference"
_happywan = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE, _VIDEO, _AUDIO),
    max_prompt_chars=25000, max_input_images=50,
    min_duration_seconds=2, max_duration_seconds=45, max_fps=24,
    supports_video_edit=True, supports_video_extension=True,
    supported_sizes=("480P", "720P", "1080P"), max_output_longest_side=2206,
    aspect_ratios=("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"),
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True,
    supports_reference_video=True, supports_reference_audio=True, supports_audio_output=True,
    exclusive_frames_and_references=True, supports_negative_prompt=False,
    # The prompt sets the shots, by shot number or timestamp (to 0.1 s); the prompt guide's examples run up to 59
    # shots in one generation (its 45-second commercial runs 32).
    max_shots=59,
    notes=(
        "Native media body (input.media: first_frame | last_frame | up to 50 reference_image, 10 reference_video "
        "(45 s at most in total) and 10 reference_audio (45 s at most in total)). Text-, image- and "
        "reference-to-video, video editing and extension: reference_task_type auto (the default: the model infers "
        "the task from the media), reference, edit or extend. A first or last frame cannot be combined with "
        "references. Duration 2-45 s (-1: the model chooses); 24 fps, mp4 or mov, with sound unless audio=false; "
        "the last frame on request. No seed, prompt rewriting or negative prompt: write exclusions in the prompt. "
        "Served only on the workspace domain ({WorkspaceId}.{region}.maas.aliyuncs.com), not dashscope.aliyuncs.com."
    ),
    source_urls=(
        _HAPPYWAN,
        "https://www.alibabacloud.com/help/en/model-studio/happywan-video-generation-prompt-guide",
        "https://www.alibabacloud.com/help/en/model-studio/happywan",
    ),
)
_LIMITS["happywan"] = _happywan
_LIMITS["happywan-prime"] = replace(
    _happywan, notes="Faster HappyWan with the standard model's capabilities. " + _happywan.notes,
)
# Not served by default: a US (Virginia) operator pins it (DASHSCOPE_VIDEO_MODEL or the backend's models).
_LIMITS["happywan-prime-us"] = replace(
    _happywan,
    notes="happywan-prime in the US deployment scope (US (Virginia) only). " + _happywan.notes,
    source_urls=(_HAPPYWAN, "https://www.alibabacloud.com/help/en/model-studio/happywan-prime-us"),
)

# --------------------------------------------------------------------------- #
# MiniMax (music + H3 video)
# --------------------------------------------------------------------------- #
# The paid Music Generation API is closed to new MiniMax accounts from 2026-08-20; existing paying users keep it.
_MINIMAX_MUSIC_NOTE = " Not available to new MiniMax accounts from 2026-08-20."
_LIMITS["music-3.0"] = ModelLimits(
    modality="music", input_modalities=(_TEXT, _LYRICS),
    max_prompt_chars=2000, max_duration_seconds=300, supports_lyrics=True,
    max_output_count=1, supported_sample_rates=(16000, 24000, 32000, 44100),
    notes="Lyrics 1-3500 chars when non-instrumental; 300s is the model ceiling." + _MINIMAX_MUSIC_NOTE,
    source_urls=("https://platform.minimax.io/docs/api-reference/music-generation",),
)
_LIMITS["music-2.6"] = ModelLimits(
    modality="music", input_modalities=(_TEXT, _LYRICS),
    max_prompt_chars=2000, supports_lyrics=True, max_output_count=1,
    supported_sample_rates=(16000, 24000, 32000, 44100),
    notes="Constraints identical to music-3.0; no duration field exposed." + _MINIMAX_MUSIC_NOTE,
    source_urls=("https://platform.minimax.io/docs/api-reference/music-generation",),
)
_LIMITS["music-cover"] = ModelLimits(
    modality="music", input_modalities=(_TEXT, _LYRICS, _AUDIO),
    max_prompt_chars=300, max_duration_seconds=360, supports_lyrics=True,
    supports_reference_audio=True, max_output_count=1,
    supported_sample_rates=(16000, 24000, 32000, 44100),
    notes="Audio-to-song cover (audio_url/base64 6s-6min <=50MB or cover_feature_id); prompt 10-300 chars, "
          "lyrics 10-1000 (transcribed when omitted)." + _MINIMAX_MUSIC_NOTE,
    source_urls=("https://platform.minimax.io/docs/api-reference/music-generation",
                 "https://platform.minimax.io/docs/api-reference/music-cover-preprocess"),
)
# H3 family (POST /v2/video_generation): image-to-video and reference-to-video are mutually exclusive, so the
# adapter keeps the frames and drops the references.
_minimax_h3 = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE, _VIDEO, _AUDIO),
    max_prompt_chars=7000, min_duration_seconds=4, max_duration_seconds=15,
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True,
    supports_reference_video=True, supports_reference_audio=True, exclusive_frames_and_references=True,
    max_input_images=9, max_output_count=1,
    aspect_ratios=("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"), supported_sizes=("768P", "2K"),
    notes="Omni video model; content[] roles pick t2v/i2v/r2v; resolution 768P|2K. References: 9 images, 3 videos "
          "and 3 audio clips (2-15 s each, 15 s in total). Text-to-video needs a concrete ratio.",
    source_urls=("https://platform.minimax.io/docs/api-reference/video-generation-v2-create",),
)
_LIMITS["MiniMax-H3"] = _minimax_h3
_LIMITS["MiniMax-H3-Highspeed"] = replace(_minimax_h3, supported_sizes=("768P",),
    notes="Faster H3; 768P only; 4-15 s. References: 9 images, 3 videos and 3 audio clips (15 s in total).")
_LIMITS["MiniMax-H3-Lite"] = replace(_minimax_h3, supported_sizes=("480P", "768P"),
    notes="Lower-cost H3; 480P/768P (default 768P); 4-15 s; reference-to-video needs a concrete ratio.")
_LIMITS["MiniMax-H3-Max"] = replace(_minimax_h3, supported_sizes=("480P", "768P"), min_duration_seconds=5,
    notes="Speed-optimized H3; 480P/768P (default 768P); 5-15 s; extra.prompt_expansion_mode "
          "disabled|balanced|quality.")

# --------------------------------------------------------------------------- #
# Vidu (Shengshu): Q4 preview, Q3, Q2, Q1 and 2.0 video; Q2 and Q1 images
# --------------------------------------------------------------------------- #
# Each mode is its own surface (text2video, img2video, start-end2video, reference2video) and a model serves only some,
# so a model with no text-to-video needs an image (min_input_images). Frames and references are exclusive modes (the
# adapter keeps the frames). Durations, resolutions and prompt lengths differ by surface: an entry spans its surfaces,
# its notes say which takes what, and the adapter (providers/vidu.py VIDEO_MODELS) moves a value to the nearest the
# surface takes. 24 fps (Vidu 2.0: 32); a 1080p frame's longest side is 1920. Checked against the model map and the
# API reference on 2026-11-28, with the China site's reference for viduq3-turbo's and viduq2's plain reference images.
# Vidu prices in credits bought in RMB, so no price is built in: operators set theirs in catalog.models (one entry
# prices viduq2 and viduq1 in both modalities, with per_second and per_image).
_VIDU = "https://platform.vidu.com/docs"
_VIDU_MODEL_MAP = f"{_VIDU}/overview/model-map"
_VIDU_Q4 = f"{_VIDU}/api-reference/video-models/vidu-q4-preview"
_VIDU_Q3 = f"{_VIDU}/api-reference/video-models/vidu-q3"
_VIDU_Q2 = f"{_VIDU}/api-reference/video-models/vidu-q2"
_VIDU_Q1 = f"{_VIDU}/api-reference/video-models/vidu-q1"
_VIDU_CN = "https://platform.vidu.cn/docs/api-reference/video-models"
_VIDU_RATIOS = ("16:9", "9:16", "1:1", "3:4", "4:3")
_vidu = ModelLimits(
    modality="video", input_modalities=(_TEXT, _IMAGE), max_output_count=1, max_fps=24,
    supports_negative_prompt=False, supports_reference_video=False, supports_reference_audio=False,
)
_LIMITS["viduq4-preview"] = replace(_vidu,
    input_modalities=(_TEXT, _IMAGE, _AUDIO), min_input_images=1, max_input_images=15, max_prompt_chars=20000,
    min_duration_seconds=3, max_duration_seconds=16, aspect_ratios=_VIDU_RATIOS,
    supported_sizes=("540p", "720p", "1080p", "2K", "4K"), max_output_longest_side=3840,
    supports_first_frame=True, supports_last_frame=False, supports_reference_image=True,
    supports_reference_audio=True, exclusive_frames_and_references=True, supports_audio_output=True,
    notes="Preview (2026-10-07): image-to-video and reference-to-video (1-15 images and up to 3 voice clips, mp3 of "
          "3-12 s) with sound; no text-to-video or last frame. 3-16 s; 540p/720p (default)/1080p/2K/4K; prompts up "
          "to 20,000 characters.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q4}/image-to-video", f"{_VIDU_Q4}/reference-to-video"))
_LIMITS["viduq3-pro"] = replace(_vidu,
    max_input_images=2, max_prompt_chars=20000, min_duration_seconds=1, max_duration_seconds=16,
    aspect_ratios=_VIDU_RATIOS, supported_sizes=("540p", "720p", "1080p"), max_output_longest_side=1920,
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=False, supports_audio_output=True,
    notes="Text-to-video, image-to-video and first-last frame with sound (the audio switch is on by default) and smart "
          "shot switching; no references. 1-16 s; 540p/720p (default)/1080p; prompts up to 20,000 characters.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q3}/text-to-video", f"{_VIDU_Q3}/image-to-video",
                 f"{_VIDU_Q3}/start-end-to-video"))
_LIMITS["viduq3-pro-fast"] = replace(_LIMITS["viduq3-pro"],
    min_input_images=1, aspect_ratios=(), supported_sizes=("720p", "1080p"),
    notes="Faster viduq3-pro: image-to-video and first-last frame with sound; no text-to-video or references. 1-16 s; "
          "720p (default)/1080p; prompts up to 20,000 characters.",
    source_urls=(f"{_VIDU_Q3}/image-to-video", f"{_VIDU_Q3}/start-end-to-video", f"{_VIDU}/overview/pricing"))
_LIMITS["viduq3-turbo"] = replace(_LIMITS["viduq3-pro"],
    max_input_images=7, supports_reference_image=True, exclusive_frames_and_references=True,
    notes="Every mode, faster than viduq3-pro: text-to-video, image-to-video, first-last frame and reference-to-video "
          "(1-7 images) with sound. 1-16 s (references 3-16 s); 540p/720p (default)/1080p; prompts up to 20,000 "
          "characters (text-to-video and references 5,000).",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q3}/text-to-video", f"{_VIDU_Q3}/image-to-video",
                 f"{_VIDU_Q3}/start-end-to-video", f"{_VIDU_Q3}/reference-to-video",
                 f"{_VIDU_CN}/vidu-q3/reference-to-video"))
_vidu_q3_reference = replace(_vidu,
    min_input_images=1, max_input_images=7, max_prompt_chars=5000, min_duration_seconds=3, max_duration_seconds=16,
    aspect_ratios=_VIDU_RATIOS, supported_sizes=("540p", "720p", "1080p"), max_output_longest_side=1920,
    supports_first_frame=False, supports_last_frame=False, supports_reference_image=True, supports_audio_output=True,
    notes="Reference-to-video only (1-7 images) with sound, smart shot switching and subjects kept consistent across "
          "shots. 3-16 s; 540p/720p (default)/1080p; prompts up to 5,000 characters.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q3}/reference-to-video"))
_LIMITS["viduq3"] = _vidu_q3_reference
_LIMITS["viduq3-mix"] = replace(_vidu_q3_reference,
    input_modalities=(_TEXT, _IMAGE, _AUDIO), supports_reference_audio=True, max_duration_seconds=15,
    supported_sizes=("720p", "1080p"),
    notes="Reference-to-video only, the best-balanced Q3: 1-7 images and 1-3 voice clips (mp3 of 3-12 s) with sound; "
          "no audio switch or off-peak mode. 3-15 s; 720p (default)/1080p; prompts up to 5,000 characters.")
_LIMITS["viduq3-ad"] = replace(_LIMITS["viduq3-mix"],
    supports_audio_output=None,
    notes="Advertising fine-tune, reference-to-video only: 1-7 images (avoid near-duplicates) and 1-3 voice clips; "
          "smart shot switching for 5-8 s ad clips; no audio switch. 3-15 s; 720p (default)/1080p; prompts up to "
          "5,000 characters.")
_LIMITS["viduq3-drama"] = replace(_LIMITS["viduq3-mix"],
    aspect_ratios=("16:9", "9:16"),
    notes="Comic-drama fine-tune, reference-to-video only: 1-7 images and 1-3 voice clips with dialogue and sound "
          "(the audio switch is on by default). 3-15 s (default 8); 720p/1080p (default); 16:9 or 9:16; prompts up "
          "to 5,000 characters.")
_LIMITS["viduq2-pro"] = replace(_vidu,
    input_modalities=(_TEXT, _IMAGE, _VIDEO), min_input_images=1, max_input_images=7, max_prompt_chars=5000,
    min_duration_seconds=1, max_duration_seconds=10, aspect_ratios=_VIDU_RATIOS,
    supported_sizes=("360p", "540p", "720p", "1080p"), max_output_longest_side=1920,
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True, supports_reference_video=True,
    exclusive_frames_and_references=True, supports_audio_output=True,
    notes="Image-to-video (prompts up to 2,000 characters; sound when asked), first-last frame (360p-1080p) and "
          "reference-to-video from 1-7 images, or 1-4 images with reference videos (one of 8 s or two of 5 s) to edit "
          "or replace; no text-to-video. 1-10 s; 540p/720p (default)/1080p.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q2}/image-to-video", f"{_VIDU_Q2}/start-end-to-video",
                 f"{_VIDU_Q2}/reference-to-video"))
_LIMITS["viduq2-turbo"] = replace(_LIMITS["viduq2-pro"],
    input_modalities=(_TEXT, _IMAGE), max_input_images=2, aspect_ratios=(), supports_reference_image=False,
    supports_reference_video=False, exclusive_frames_and_references=None,
    notes="Fast image-to-video (prompts up to 2,000 characters; sound when asked) and first-last frame (360p-1080p); "
          "no text-to-video or references. 1-10 s; 540p/720p (default)/1080p.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q2}/image-to-video", f"{_VIDU_Q2}/start-end-to-video"))
_LIMITS["viduq2-pro-fast"] = replace(_LIMITS["viduq2-turbo"],
    supported_sizes=("720p", "1080p"), supports_audio_output=None,
    notes="Lowest-priced Q2, 2-3x faster than viduq2-turbo: image-to-video and first-last frame; no text-to-video, "
          "references or audio switch. 1-10 s; 720p (default)/1080p.",
    source_urls=(f"{_VIDU_Q2}/start-end-to-video", f"{_VIDU}/api-reference/updates", f"{_VIDU}/overview/pricing"))
_LIMITS["viduq2"] = replace(_vidu,
    max_input_images=7, max_prompt_chars=5000, min_duration_seconds=1, max_duration_seconds=10,
    aspect_ratios=_VIDU_RATIOS, supported_sizes=("540p", "720p", "1080p"), max_output_longest_side=1920,
    supports_first_frame=False, supports_last_frame=False, supports_reference_image=True, supports_audio_output=True,
    notes="Text-to-video (sound by default) and reference-to-video from 1-7 images (silent); no frames. 1-10 s; "
          "540p/720p (default)/1080p; prompts up to 5,000 characters.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q2}/text-to-video", f"{_VIDU_Q2}/reference-to-video",
                 f"{_VIDU_CN}/vidu-q2/reference-to-video"))
_LIMITS["viduq1"] = replace(_vidu,
    max_input_images=7, max_prompt_chars=5000, min_duration_seconds=5, max_duration_seconds=5,
    aspect_ratios=_VIDU_RATIOS, supported_sizes=("1080p",), max_output_longest_side=1920,
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True,
    exclusive_frames_and_references=True, supports_audio_output=True,
    notes="Every mode: text-to-video, image-to-video (prompts up to 2,000 characters), first-last frame and "
          "reference-to-video (1-7 images); 5 s at 1080p; sound when asked on text- and image-to-video; watermark and "
          "movement amplitude.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q1}/text-to-video", f"{_VIDU_Q1}/image-to-video",
                 f"{_VIDU_Q1}/start-end-to-video", f"{_VIDU_Q1}/reference-to-video"))
_LIMITS["viduq1-classic"] = replace(_LIMITS["viduq1"],
    min_input_images=1, max_input_images=2, aspect_ratios=(), supports_reference_image=False,
    exclusive_frames_and_references=None,
    notes="Richer transitions and camera movement than viduq1: image-to-video (prompts up to 2,000 characters; sound "
          "when asked) and first-last frame; no text-to-video or references. 5 s at 1080p; watermark and movement "
          "amplitude.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU_Q1}/image-to-video", f"{_VIDU_Q1}/start-end-to-video"))
_LIMITS["vidu2.0"] = replace(_vidu,
    min_input_images=1, max_input_images=7, min_duration_seconds=4, max_duration_seconds=8, max_fps=32,
    aspect_ratios=_VIDU_RATIOS, supported_sizes=("360p", "720p", "1080p"), max_output_longest_side=1920,
    supports_first_frame=True, supports_last_frame=True, supports_reference_image=True,
    exclusive_frames_and_references=True,
    notes="Fast: image-to-video and first-last frame (4 or 8 s, 8 s at 720p only) and reference-to-video (1-7 "
          "images, 4 s at 360p/720p); no text-to-video; 32 fps; 360p/720p/1080p; movement amplitude.",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU}/overview/pricing", f"{_VIDU}/overview/faq",
                 f"{_VIDU}/api-reference/updates"))
# Images (POST /ent/v2/reference2image) under the same ids: viduq2 and viduq1 are image models too.
_MODALITY_LIMITS[("viduq2", "image")] = ModelLimits(
    modality="image", input_modalities=(_TEXT, _IMAGE), supports_image_to_image=True, max_input_images=7,
    max_output_count=1, max_prompt_chars=2000,
    aspect_ratios=("16:9", "9:16", "1:1", "3:4", "4:3", "21:9", "2:3", "3:2"), supported_sizes=("1080p", "2K", "4K"),
    notes="Text-to-image, image editing and reference-to-image from 0-7 images; one image per task; 1080p "
          "(default)/2K/4K. With input images and no ratio the output keeps the first image's (aspect_ratio auto).",
    source_urls=(_VIDU_MODEL_MAP, f"{_VIDU}/api-reference/image-generation"),
)
_MODALITY_LIMITS[("viduq1", "image")] = replace(_MODALITY_LIMITS[("viduq2", "image")],
    min_input_images=1, aspect_ratios=_VIDU_RATIOS, supported_sizes=("1080p",),
    notes="Reference-to-image only, from 1-7 images; one image per task at 1080p.")

# --------------------------------------------------------------------------- #
# ElevenLabs (music)
# --------------------------------------------------------------------------- #
_LIMITS["music_v1"] = ModelLimits(
    modality="music", input_modalities=(_TEXT,),
    max_prompt_chars=4100, min_duration_seconds=3, max_duration_seconds=600,
    supports_lyrics=True, max_output_count=1,
    supported_sample_rates=(8000, 16000, 22050, 24000, 32000, 44100, 48000),
    notes="API default during v1->v2 transition; lyrics via prompt or composition_plan.",
    source_urls=("https://elevenlabs.io/docs/api-reference/music/compose",),
)
_LIMITS["music_v2"] = ModelLimits(
    modality="music", input_modalities=(_TEXT, _AUDIO),
    max_prompt_chars=4100, min_duration_seconds=3, max_duration_seconds=600,
    supports_lyrics=True, supports_reference_audio=True, max_output_count=1,
    supported_sample_rates=(8000, 16000, 22050, 24000, 32000, 44100, 48000),
    notes="Default in Eleven Music UI; audio reference via composition_plan conditioning_ref.",
    source_urls=("https://elevenlabs.io/docs/api-reference/music/compose",
                 "https://elevenlabs.io/docs/eleven-creative/products/music"),
)
_LIMITS["music_v2_5"] = replace(_LIMITS["music_v2"],
    notes="Most advanced Eleven Music model: better quality and prompt adherence than music_v2; inpainting, audio "
          "reference (composition_plan conditioning_ref) and composition plans (chunks of 3-120 s).",
    source_urls=("https://elevenlabs.io/docs/api-reference/music/compose",
                 "https://elevenlabs.io/docs/overview/models"))

# --------------------------------------------------------------------------- #
# UdioAPI (chirp)
# --------------------------------------------------------------------------- #
# Every model takes a 5000-character Custom Mode prompt (Inspiration Mode: 3000), style <= 1000 and title <= 80.
# The current models are chirp-v6/-mini/-wild; legacy ids are still accepted but remapped: chirp-v5 and
# chirp-v5-5 run on chirp-v6, the older ones on chirp-v6-mini.
_chirp = ModelLimits(
    modality="music", input_modalities=(_TEXT,),
    max_prompt_chars=5000, supports_lyrics=True, max_output_count=2,
    notes="style <=1000 chars, title <=80; duration param ignored.",
    source_urls=("https://udioapi.pro/docs/v2-generate",),
)
_LIMITS["chirp-v6"] = replace(_chirp, notes="Current flagship; style <=1000 chars, title <=80; duration ignored.")
_LIMITS["chirp-v6-mini"] = replace(_chirp,
    notes="Lower-cost current model (the default when model is omitted); style <=1000, title <=80.")
_LIMITS["chirp-v6-wild"] = replace(_chirp,
    notes="Current chirp-v6 variant (billed like chirp-v6); style <=1000, title <=80.")
_LIMITS["chirp-v4-0"] = replace(_chirp, replacement="chirp-v6-mini",
    notes="Legacy id, served by chirp-v6-mini; style <=1000, title <=80.")
_LIMITS["chirp-v4-5"] = replace(_chirp, replacement="chirp-v6-mini",
    notes="Legacy id, served by chirp-v6-mini; style <=1000, title <=80.")
_LIMITS["chirp-v4-5-plus"] = replace(_chirp, replacement="chirp-v6-mini",
    notes="Legacy id, served by chirp-v6-mini; style <=1000, title <=80.")
_LIMITS["chirp-v5"] = replace(_chirp, replacement="chirp-v6",
    notes="Legacy id, served by chirp-v6; style <=1000, title <=80; duration ignored.")
_LIMITS["chirp-v5-5"] = replace(_chirp, replacement="chirp-v6",
    min_duration_seconds=10, max_duration_seconds=360,
    notes="Legacy id, served by chirp-v6; the only id accepting duration (10-360s, default 20, Custom Mode only).",
    source_urls=("https://udioapi.pro/docs/v2-generate", "https://udioapi.pro/docs/changelog"))

# --------------------------------------------------------------------------- #
# Mureka (song)
# --------------------------------------------------------------------------- #
# POST /v1/song/generate takes model auto | mureka-7.6 | mureka-o2 | mureka-8 | mureka-9 | mureka-9.5; lyrics
# <= 5000 characters, prompt <= 1024, n 1-3 (default 2).
_mureka_song = ModelLimits(
    modality="music", input_modalities=(_TEXT, _LYRICS, _AUDIO),
    max_prompt_chars=1024, supports_lyrics=True, supports_reference_audio=True,
    supports_continuation_audio=True, max_output_count=3,
    notes="Lyrics <= 5000 chars; continuation via separate /song/extend; reference via reference_id/vocal_id/melody_id.",
    source_urls=("https://platform.mureka.ai/docs/api/operations/post-v1-song-generate.html",
                 "https://platform.mureka.ai/docs/en/changelog.html"),
)
_LIMITS["mureka-9.5"] = replace(_mureka_song, notes="Latest Mureka model (2026-08-28). " + _mureka_song.notes)
_LIMITS["mureka-9"] = replace(_mureka_song, notes="Mureka 9 (2026-04-09). " + _mureka_song.notes)
_LIMITS["mureka-8"] = replace(_mureka_song, notes="Mureka 8 (2026-03-02). " + _mureka_song.notes)
_LIMITS["mureka-7.6"] = replace(_mureka_song, notes="Mureka 7.6 (2025-12-09). " + _mureka_song.notes)
_LIMITS["mureka-o2"] = replace(_mureka_song,
    notes="Reasoning music model (2025-12-09); no vocal_id or melody_id. Lyrics <= 5000 chars; reference via "
          "reference_id.")

# --------------------------------------------------------------------------- #
# ACE-Step (self-hosted / acemusic.ai cloud)
# --------------------------------------------------------------------------- #
# The official ace-step model cards do not publish hard numeric limits; the
# adapter accepts prompt + structured lyrics + a source/continuation audio
# (src_audio_path, task_type=cover) and an audio_duration knob. Modelled here
# from the adapter contract + the official acestep.sh defaults.
_acestep = ModelLimits(
    modality="music", input_modalities=(_TEXT, _LYRICS, _AUDIO),
    supports_lyrics=True, supports_reference_audio=True,
    supports_continuation_audio=True, max_output_count=4,
    notes="src_audio_path carries reference/continuation audio (task_type=cover); audio_duration controls length.",
    source_urls=("https://raw.githubusercontent.com/ace-step/ace-step-skills/main/skills/acestep/scripts/acestep.sh",
                 "https://huggingface.co/ACE-Step/acestep-v15-xl-base"),
)
# Checkpoints: acestep-v15-{turbo,sft,base} (2B DiT) and acestep-v15-xl-{turbo,sft,base} (4B DiT, ACE-Step 1.5 XL).
for _model in ("acestep-v15-turbo", "acestep-v15-sft", "acestep-v15-base", "acestep-v15-turbo-shift3",
               "acestep-v15-xl-turbo", "acestep-v15-xl-sft", "acestep-v15-xl-base", "ace-step-1.5"):
    _LIMITS[_model] = _acestep


# Speech constraints checked against official APIs on 2026-10-03.
_LIMITS["azure-tts"] = ModelLimits(
    modality="audio", input_modalities=(_TEXT,), supports_voice_cloning=False, supports_voice_design=False,
    supports_instructions=False, supports_seed=False, supports_word_timestamps=False, min_speed=0.5, max_speed=2,
    supported_file_formats=("mp3", "wav", "pcm", "opus"),
    supported_sample_rates=(8000, 16000, 22050, 24000, 44100, 48000),
    source_urls=("https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-services-quotas-and-limits",
                 "https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-synthesis-markup-voice",
                 "https://learn.microsoft.com/en-us/python/api/azure-cognitiveservices-speech/azure.cognitiveservices.speech.speechsynthesisoutputformat"),
    notes="Official Speech SDK; 64 KiB escaped synthesis message, up to 10 minutes of audio. "
          "MP3 and Ogg Opus have format-specific sample rates; language requires a locale and a compatible multilingual voice.",
)
_openai_speech = ModelLimits(
    modality="audio", input_modalities=(_TEXT,), max_prompt_chars=4096,
    supports_voice_cloning=True, max_voice_samples=1, supports_instructions=True,
    supports_seed=False, supports_language=False, supports_word_timestamps=False,
    # OpenAI's prompt-to-voice voices work only in GPT-Live sessions, not on /v1/audio/speech.
    supports_voice_design=False,
    min_speed=0.25, max_speed=4,
    supported_file_formats=("mp3", "opus", "aac", "flac", "wav", "pcm"),
    source_urls=("https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create",
                 "https://developers.openai.com/api/docs/guides/custom-voices"),
    notes="Cloning requires eligible account access, operator opt-in and a consent recording. PCM is 24 kHz mono. "
          "Voices designed from a description (prompt-to-voice) work only with GPT-Live, so none are designed here.",
)
# OpenAI deprecated every /v1/audio/speech model on 2026-10-01 (shutdown 2027-01-06). Its suggested replacement,
# gpt-realtime-2.1-mini, runs on the Realtime API and is not served by the speech endpoint.
_openai_speech = replace(_openai_speech,
    deprecated_on="2026-10-01", retired_on="2027-01-06",
    notes=_openai_speech.notes + " Shuts down on 2027-01-06; OpenAI's replacement (gpt-realtime-2.1-mini) is "
          "Realtime-API only.",
    source_urls=(*_openai_speech.source_urls, _OPENAI_DEPRECATIONS,
                 "https://developers.openai.com/api/docs/guides/text-to-speech"))
for _model in ("gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-12-15"):
    _LIMITS[_model] = _openai_speech
for _model in ("tts-1", "tts-1-hd"):
    _LIMITS[_model] = replace(_openai_speech, supports_instructions=False, supports_voice_cloning=False)
_eleven_speech = ModelLimits(
    modality="audio", input_modalities=(_TEXT,), supports_voice_cloning=True, supports_voice_design=True,
    max_voice_samples=10, supports_instructions=False, min_speed=0.7, max_speed=1.2,
    supports_seed=True, supports_language=True, supports_preview_text=True, supports_word_timestamps=True,
    supported_file_formats=("mp3", "pcm", "wav", "opus"),
    supported_sample_rates=(8000, 16000, 22050, 24000, 32000, 44100, 48000),
    source_urls=("https://elevenlabs.io/docs/api-reference/text-to-speech/convert",
                 "https://elevenlabs.io/docs/api-reference/text-to-speech/convert-with-timestamps",
                 "https://elevenlabs.io/docs/api-reference/voices/ivc/create",
                 "https://elevenlabs.io/docs/api-reference/text-to-voice/design",
                 "https://elevenlabs.io/docs/api-reference/text-to-voice/create"),
    notes="Output encoding combinations and account plan restrictions apply; WAV wraps PCM as mono S16LE. "
          "Voice Design takes a 20-1,000 character description and 100-1,000 characters of preview text (or writes "
          "its own); the gateway saves the first preview as the voice, which then works with every model.",
)
for _model, _chars in (("eleven_v3", 5000), ("eleven_multilingual_v2", 10000),
                       ("eleven_flash_v2_5", 40000)):
    # eleven_multilingual_v2 detects the language from the text and has no language setting.
    _LIMITS[_model] = replace(_eleven_speech, max_prompt_chars=_chars,
                              supports_language=_model != "eleven_multilingual_v2")
# ElevenLabs lists eleven_turbo_v2_5 as deprecated in favour of eleven_flash_v2_5 without a date; 2026-10-29 is
# the day that listing was checked.
_LIMITS["eleven_turbo_v2_5"] = replace(_eleven_speech, max_prompt_chars=40000,
    deprecated_on="2026-10-29", replacement="eleven_flash_v2_5",
    notes="Deprecated: functionally equivalent to eleven_flash_v2_5 with higher latency. " + _eleven_speech.notes,
    source_urls=(*_eleven_speech.source_urls, "https://elevenlabs.io/docs/overview/models"))
# Eleven v4 (2026-09-28) has only Stability and Similarity settings: no speed control and no SSML.
_eleven_v4 = replace(_eleven_speech, min_speed=1.0, max_speed=1.0,
    notes="No speed or style setting (speed stays 1.0) and no SSML; 90+ languages; audio tags. "
          + _eleven_speech.notes,
    source_urls=(*_eleven_speech.source_urls, "https://elevenlabs.io/docs/overview/models",
                 "https://elevenlabs.io/docs/overview/capabilities/text-to-speech/eleven-v4"))
# ElevenLabs' character-limit table gives Eleven v4 100,000 characters a request (checked 2026-12-14).
_LIMITS["eleven_v4"] = replace(_eleven_v4, max_prompt_chars=100000)
_LIMITS["eleven_v4_turbo"] = replace(_eleven_v4,
    notes="Real-time Eleven v4 (~100 ms median inference). " + _eleven_v4.notes)
_MINIMAX_SPEECH_DOCS = ("https://platform.minimax.io/docs/api-reference/speech-t2a-http",
                        "https://platform.minimax.io/docs/api-reference/voice-cloning-clone",
                        "https://platform.minimax.io/docs/api-reference/voice-design-design",
                        "https://platform.minimax.io/docs/guides/models-intro")
# language_boost by ISO code; speech-01 and speech-02 lack three of them.
_MINIMAX_LANGUAGES = tuple(
    "zh en ar ru es fr pt de tr nl uk vi id ja it ko th pl ro el cs fi hi bg da he ms fa sk sv hr tl hu no sl ca nn ta "
    "af".split())
_MINIMAX_LANGUAGES_BEFORE_2_6 = tuple(code for code in _MINIMAX_LANGUAGES if code not in {"fa", "tl", "ta"})
_minimax_speech = ModelLimits(
    modality="audio", input_modalities=(_TEXT,), max_prompt_chars=9999,
    supports_voice_cloning=True, max_voice_samples=1, supports_voice_design=True, supports_instructions=False,
    supports_seed=False, supports_language=True, supported_languages=_MINIMAX_LANGUAGES,
    supports_preview_text=True, supports_word_timestamps=True, min_speed=0.5, max_speed=2,
    supported_file_formats=("mp3", "pcm", "flac", "wav", "opus"),
    supported_sample_rates=(8000, 16000, 22050, 24000, 32000, 44100),
    source_urls=_MINIMAX_SPEECH_DOCS,
    notes="Cloning takes one MP3/M4A/WAV sample of 10 s-5 min (up to 20 MB), optionally a prompt clip under 8 s with "
          "its transcript, a sample transcript checked by ASR (up to 200 characters) and preview text read by the "
          "model; voice design takes a description and up to 500 characters of preview text. A clone or designed "
          "voice not used within seven days is deleted; its fee is charged on first use.",
)
# speech-2.8 is MiniMax's current speech generation; 2.6 and 02 are listed as legacy models (still sold at the same
# prices). speech-01 is no longer listed among MiniMax's models or prices, though T2A still accepts the id: the
# catalogue deprecates it from the day that was checked (2026-12-14).
for _model in ("speech-2.8-hd", "speech-2.8-turbo"):
    _LIMITS[_model] = _minimax_speech
for _model in ("speech-2.6-hd", "speech-2.6-turbo", "speech-02-hd", "speech-02-turbo"):
    _LIMITS[_model] = replace(_minimax_speech, notes="Legacy model (MiniMax lists speech-2.8 first). "
                                                     + _minimax_speech.notes,
                              supported_languages=_MINIMAX_LANGUAGES_BEFORE_2_6 if _model.startswith("speech-02")
                              else _MINIMAX_LANGUAGES)
for _model, _replacement in (("speech-01-hd", "speech-2.8-hd"), ("speech-01-turbo", "speech-2.8-turbo")):
    _LIMITS[_model] = replace(_minimax_speech, deprecated_on="2026-12-14", replacement=_replacement,
                              supported_languages=_MINIMAX_LANGUAGES_BEFORE_2_6,
                              notes="No longer listed among MiniMax's models or prices; T2A still accepts the id. "
                                    + _minimax_speech.notes)
# The ctaigw aggregator serves speech-2.8 under its own names with MiniMax's API (T2A at .../v1/t2a_v2, voice
# design at .../v1/voice_design with its own model name, minimax-voice-design); it answers the official ids with
# model_not_found (checked 2026-12-14).
for _model in ("speech-2.8-hd", "speech-2.8-turbo"):
    _LIMITS[f"minimax-{_model}"] = replace(_minimax_speech, notes=f"The ctaigw aggregator's name for {_model}. "
                                                                   + _minimax_speech.notes)

# Gemini 3.8 TTS (Gemini API, September 2026): Interactions API speech, voice design through the Voices API. Input is
# limited by tokens (8,192), not characters; pace and style come from instructions (speech_metadata.style).
_gemini_tts = ModelLimits(
    modality="audio", input_modalities=(_TEXT,), max_prompt_tokens=8192,
    supports_voice_cloning=False, supports_voice_design=True, supports_instructions=True,
    supports_seed=False, supports_language=True, supports_preview_text=False, supports_word_timestamps=False,
    supported_file_formats=("wav", "pcm"), supported_sample_rates=(8000, 16000, 24000),
    source_urls=("https://ai.google.dev/gemini-api/docs/speech-generation",
                 "https://ai.google.dev/gemini-api/docs/voice-design",
                 "https://aistudio.google.com/api-reference/voices/create-voice"),
    notes="24 kHz mono 16-bit WAV (or raw PCM) inline; 30 prebuilt voices plus designed voice_ ids, which work with "
          "both 3.8 TTS models. A design takes a description (and optionally a BCP-47 language) and returns a WAV "
          "sample; stored voices expire after a year without use, 200 per project.",
)
_LIMITS["gemini-3.8-flash-tts"] = replace(_gemini_tts, notes="130 languages; maximum fidelity and acting. "
                                                             + _gemini_tts.notes)
_LIMITS["gemini-3.8-flash-lite-tts"] = replace(_gemini_tts, notes="101 languages; faster and cheaper. "
                                                                  + _gemini_tts.notes)


# Model Studio non-real-time speech (Qwen-Audio-TTS, CosyVoice), checked 2026-12-14: one HTTP call returns a 24-hour
# URL of the audio. A designed voice is bound to the model it was designed for (target_model) and speaks only there.
_MODEL_STUDIO_SPEECH_DOCS = ("https://help.aliyun.com/en/model-studio/qwen-audio-tts-http-api",
                             "https://help.aliyun.com/en/model-studio/voice-design-api-references",
                             "https://help.aliyun.com/en/model-studio/tts-model")
_dashscope_speech = ModelLimits(
    modality="audio", input_modalities=(_TEXT,), supports_voice_cloning=False, supports_voice_design=True,
    supports_instructions=True, min_speed=0.5, max_speed=2,
    supports_seed=True, supports_language=True, supports_preview_text=True, supports_word_timestamps=False,
    # language_hints (Filipino is ``fil``; ``tl`` is sent as it).
    supported_languages=("zh", "en", "fr", "de", "ja", "ko", "ru", "pt", "th", "id", "vi", "es", "it", "ms", "fil",
                         "tl", "ar"),
    supported_file_formats=("mp3", "wav", "pcm", "opus"),
    supported_sample_rates=(8000, 12000, 16000, 22050, 24000, 44100, 48000),
    source_urls=_MODEL_STUDIO_SPEECH_DOCS,
    notes="Voice design takes a description of up to 500 characters and 15-200 characters of preview text (Chinese "
          "or English) and makes a Chinese or English voice bound to this model; 1,000 cloned and designed voices "
          "an account. Opus takes 8/12/16/24/48 kHz and a 6-510 kbps bitrate.",
)
for _model, _note in (
    ("qwen-audio-3.1-tts-plus", "Qwen-Audio-TTS 3.1, quality tier (Beijing, Singapore). "),
    ("qwen-audio-3.1-tts-flash", "Qwen-Audio-TTS 3.1, low-latency tier, the widest language list (Beijing, "
                                 "Singapore, EU). "),
    ("qwen-audio-3.0-tts-plus", "Qwen-Audio-TTS 3.0 (Beijing, Singapore); its own system voices. "),
    ("qwen-audio-3.0-tts-flash", "Qwen-Audio-TTS 3.0 (Beijing, Singapore); its own system voices. "),
    ("cosyvoice-v3.5-plus", "CosyVoice 3.5 (Beijing): no system voices, only cloned or designed ones. "),
    ("cosyvoice-v3.5-flash", "CosyVoice 3.5 (Beijing): no system voices, only cloned or designed ones. "),
    ("cosyvoice-v3-plus", "CosyVoice 3 (Beijing, Singapore); instructions up to 100 characters. "),
    ("cosyvoice-v3-flash", "CosyVoice 3 (Beijing, Singapore); instructions up to 100 characters. "),
):
    _LIMITS[_model] = replace(_dashscope_speech, notes=_note + _dashscope_speech.notes)


# Fish Audio (checked 2026-12-14), through the official SDK: POST /v1/tts with the model in a header, voice models made
# from recordings (POST /model) and voice design (voice-design-1). A voice model speaks with every speech model. No
# text limit is published; delivery directions are written in [brackets] in the text (s1: a fixed set of (parenthesis)
# tags), so there is no separate instructions field.
_FISH_SPEECH_DOCS = ("https://docs.fish.audio/api-reference/endpoint/openapi-v1/text-to-speech",
                     "https://docs.fish.audio/api-reference/endpoint/model/create-model",
                     "https://docs.fish.audio/api-reference/endpoint/openapi-v1/voice-design",
                     "https://docs.fish.audio/developer-guide/models-pricing/models-overview")
_fish_speech = ModelLimits(
    modality="audio", input_modalities=(_TEXT,), supports_voice_cloning=True, max_voice_samples=20,
    supports_voice_design=True, supports_instructions=False, min_speed=0.5, max_speed=2,
    supports_seed=False, supports_language=True, supports_preview_text=True, supports_word_timestamps=False,
    supported_file_formats=("mp3", "wav", "pcm", "opus"),
    supported_sample_rates=(8000, 16000, 24000, 32000, 44100, 48000),
    source_urls=_FISH_SPEECH_DOCS,
    notes="MP3 at 32/44.1 kHz (64/128/192 kbps), WAV or PCM at 8-44.1 kHz (16-bit mono), Opus at 48 kHz. Cloning "
          "makes a private voice model from up to 20 WAV/MP3/M4A/Opus recordings (transcripts optional); voice design "
          "takes a description of up to 2,000 characters and up to 150 characters of preview text.",
)
for _model, _note in (
    ("s3-pro", "S3 Pro, Fish Audio's recommended model: 68 languages, [bracket] directions, paired tags such as "
               "<whisper>, multi-speaker <|speaker:N|> dialogue. "),
    ("s3-pro-free", "S3 Pro at $0 under fair-use limits, for testing and prototyping (no latency \"low\"); served when "
                    "configured. "),
    ("drama-3", "Drama 3: performances directed line by line in plain language, with sounds, pauses and paired tags. "),
    ("s2.1-pro", "S2.1-Pro (legacy): 83 languages, [bracket] directions, multi-speaker dialogue. "),
    ("s2-pro", "S2-Pro (legacy, open-source): 80+ languages, [bracket] directions, multi-speaker dialogue. "),
):
    _LIMITS[_model] = replace(_fish_speech, notes=_note + _fish_speech.notes)
# S1 was deprecated on 2026-10-08 and retires on 2026-12-31; after that Fish Audio serves s1 requests with s3-pro.
_LIMITS["s1"] = replace(_fish_speech, deprecated_on="2026-10-08", retired_on="2026-12-31", replacement="s3-pro",
    notes="S1: 13 languages, (parenthesis) emotion tags, no multi-speaker dialogue. " + _fish_speech.notes,
    source_urls=(*_FISH_SPEECH_DOCS, "https://docs.fish.audio/developer-guide/models-pricing/deprecations"))

# Named design models accept a description independently of a speech model.
for _model, _docs in (
    ("minimax-voice-design", _MINIMAX_SPEECH_DOCS),
    ("eleven_ttv_v3", _eleven_speech.source_urls),
    ("eleven_multilingual_ttv_v2", _eleven_speech.source_urls),
    ("voice-enrollment", _MODEL_STUDIO_SPEECH_DOCS),
    ("voice-design-1", _FISH_SPEECH_DOCS),
):
    _LIMITS[_model] = ModelLimits(
        modality="audio", input_modalities=(_TEXT,), supports_voice_design=True,
        supports_voice_cloning=False, supports_preview_text=True, source_urls=_docs,
        notes="Voice design only. Use POST /v1/voices/designs.",
    )


# --------------------------------------------------------------------------- #
# Transcription (speech-to-text), checked against the official docs on 2026-12-17
# --------------------------------------------------------------------------- #
# ``supports_*`` False marks what a model is documented to lack; the router never sends such a request there.
_MIB = 1024 * 1024
_OPENAI_STT = ("https://developers.openai.com/api/docs/guides/speech-to-text",
               "https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create")
_openai_stt = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=25 * _MIB,
    supported_input_formats=("flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm"),
    supports_segment_timestamps=False, supports_word_timestamps=False, supports_diarization=False,
    supports_prompt=True, supports_keyterms=False, source_urls=_OPENAI_STT,
    notes="POST /v1/audio/transcriptions: an upload of up to 25 MB (no URL input).",
)
_LIMITS["gpt-transcribe"] = replace(_openai_stt, supports_keyterms=True,
    notes="OpenAI's current file transcription model (July 2026): languages, key terms (keywords) and a prompt; "
          "text only (no timestamps or speakers). " + _openai_stt.notes,
    source_urls=(*_OPENAI_STT, "https://developers.openai.com/api/docs/models/gpt-transcribe"))
# OpenAI deprecated every other file transcription model (and the translations endpoint) on 2026-08-26, shutting
# them down on 2027-02-26; gpt-4o-mini-transcribe-2025-03-20 goes earlier, on 2027-01-20.
_OPENAI_STT_RETIREMENT = dict(deprecated_on="2026-08-26", retired_on="2027-02-26", replacement="gpt-transcribe")
for _model in ("gpt-4o-transcribe", "gpt-4o-mini-transcribe", "gpt-4o-mini-transcribe-2025-12-15"):
    _LIMITS[_model] = replace(_openai_stt, **_OPENAI_STT_RETIREMENT,
        notes="Text only (JSON). Shuts down on 2027-02-26. " + _openai_stt.notes,
        source_urls=(*_OPENAI_STT, _OPENAI_DEPRECATIONS))
_LIMITS["gpt-4o-mini-transcribe-2025-03-20"] = replace(_openai_stt, deprecated_on="2026-07-20",
    retired_on="2027-01-20", replacement="gpt-4o-mini-transcribe-2025-12-15",
    notes="Text only (JSON). Shuts down on 2027-01-20. " + _openai_stt.notes,
    source_urls=(*_OPENAI_STT, _OPENAI_DEPRECATIONS))
_LIMITS["gpt-4o-transcribe-diarize"] = replace(_openai_stt, **_OPENAI_STT_RETIREMENT,
    supports_segment_timestamps=True, supports_diarization=True, supports_prompt=False,
    notes="Speaker-labelled segments (diarized_json; a chunking strategy past 30 s); no prompt. Shuts down on "
          "2027-02-26. " + _openai_stt.notes,
    source_urls=(*_OPENAI_STT, _OPENAI_DEPRECATIONS))
_LIMITS["whisper-1"] = replace(_openai_stt, **_OPENAI_STT_RETIREMENT,
    supports_segment_timestamps=True, supports_word_timestamps=True,
    notes="Timed segments and words (verbose_json); a prompt of up to 224 tokens. Shuts down on 2027-02-26. "
          + _openai_stt.notes,
    source_urls=(*_OPENAI_STT, _OPENAI_DEPRECATIONS))

_XAI_STT = ("https://docs.x.ai/developers/model-capabilities/audio/speech-to-text",
            "https://docs.x.ai/developers/rest-api-reference/inference/voice")
_LIMITS["grok-voice-transcribe-2.0"] = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=500 * _MIB,
    supported_input_formats=("wav", "mp3", "ogg", "opus", "flac", "aac", "mp4", "m4a", "mkv", "webm", "avi", "mov"),
    supports_segment_timestamps=True, supports_word_timestamps=True, supports_diarization=True,
    supports_prompt=False, supports_keyterms=True, max_keyterms=100, source_urls=_XAI_STT,
    notes="POST /v1/stt: an upload of up to 500 MB or a URL xAI fetches; 38+ languages detected (switches "
          "included); every word timed, speakers labelled on request; up to 100 key terms of 50 characters. "
          "Segments are the words grouped into sentences by the gateway.",
)
# grok-voice-transcribe-1.0 reached end of life on 2026-10-02; xAI serves its name with 2.0.
_LIMITS["grok-voice-transcribe-1.0"] = replace(_LIMITS["grok-voice-transcribe-2.0"], deprecated_on="2026-09-18",
    retired_on="2026-10-02", replacement="grok-voice-transcribe-2.0",
    notes="End of life on 2026-10-02 (requests reach 2.0).",
    source_urls=(*_XAI_STT, "https://docs.x.ai/developers/release-notes"))

_ELEVEN_STT = ("https://elevenlabs.io/docs/api-reference/speech-to-text/convert",
               "https://elevenlabs.io/docs/overview/capabilities/speech-to-text",
               "https://elevenlabs.io/docs/overview/models")
_eleven_stt = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=5 * 1024 * _MIB,
    max_input_duration_seconds=15 * 3600,
    supported_input_formats=("aac", "aiff", "ogg", "opus", "mp3", "wav", "flac", "m4a", "webm", "mp4", "avi", "mkv",
                             "mov", "wma", "flv", "mpeg", "3gp"),
    supports_segment_timestamps=True, supports_word_timestamps=True, supports_diarization=True, max_speakers=32,
    supports_prompt=False, supports_keyterms=True, max_keyterms=1000, source_urls=_ELEVEN_STT,
    notes="POST /v1/speech-to-text: an upload or a URL ElevenLabs fetches (source_url), up to 5 GB and 15 hours; "
          "every word timed, speakers labelled (up to 32); up to 1,000 key terms of 50 characters and five words "
          "(billed as an add-on, not in the estimate). Segments are the words grouped into sentences by the gateway.",
)
_LIMITS["scribe_v3"] = replace(_eleven_stt, notes="Scribe v3 (2026-11-09), ElevenLabs' recommended model. "
                                                  + _eleven_stt.notes)
_LIMITS["scribe_v2"] = replace(_eleven_stt, notes="Scribe v2 (previous model). " + _eleven_stt.notes)
_LIMITS["scribe_v2_medical"] = replace(_eleven_stt, notes="Scribe v2 tuned for medical speech. " + _eleven_stt.notes)
# Scribe v1's removal was announced on 2026-06-08 for 2026-07-09; ElevenLabs now serves its names with Scribe v3.
_LIMITS["scribe_v1"] = replace(_eleven_stt, deprecated_on="2026-06-08", retired_on="2026-07-09",
    replacement="scribe_v3", notes="Removed on 2026-07-09; requests naming it are served by Scribe v3.",
    source_urls=(*_ELEVEN_STT, "https://elevenlabs.io/docs/changelog"))

_FISH_STT = ("https://docs.fish.audio/api-reference/endpoint/openapi-v1/speech-to-text",
             "https://docs.fish.audio/developer-guide/models-pricing/models/transcribe-2")
_fish_stt = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_duration_seconds=3600,
    supported_input_formats=("wav", "mp3", "aac", "m4a", "mp4", "flac", "ogg", "opus", "webm", "mkv", "mov"),
    supports_segment_timestamps=True, supports_word_timestamps=True, supports_diarization=True,
    supports_prompt=False, supports_keyterms=False, source_urls=_FISH_STT,
    notes="POST /v1/asr through the SDK (scope stt:write): an upload (no URL input) of up to 60 minutes; words "
          "timed (Chinese and Japanese: characters) without punctuation, speaker turns as the segments.",
)
_LIMITS["transcribe-2-pro"] = replace(_fish_stt, supports_keyterms=True, max_keyterms=128,
    notes="Transcribe 2 Pro (2026-12-02), Fish Audio's recommended model; up to 128 key terms. " + _fish_stt.notes)
_LIMITS["transcribe-1-pro"] = replace(_fish_stt, notes="Transcribe 1 Pro. " + _fish_stt.notes)
# transcribe-1 was deprecated on 2026-10-29 and retires on 2026-12-31; Fish Audio then serves it with
# transcribe-2-pro.
_LIMITS["transcribe-1"] = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=50 * _MIB,
    supported_input_formats=("wav", "mp3", "aac", "flac", "ogg", "opus"),
    supports_segment_timestamps=True, supports_word_timestamps=False, supports_diarization=False,
    supports_prompt=False, supports_keyterms=False,
    deprecated_on="2026-10-29", retired_on="2026-12-31", replacement="transcribe-2-pro",
    notes="Short clips, up to 50 MiB; language and timestamps only. Retires on 2026-12-31.",
    source_urls=(*_FISH_STT, "https://docs.fish.audio/developer-guide/models-pricing/deprecations"),
)

_LIMITS["asr-1.0"] = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=50 * _MIB, max_input_duration_seconds=500,
    supported_input_formats=("wav", "aiff", "flac", "m4a", "mp3", "aac", "opus", "ogg"),
    supports_segment_timestamps=True, supports_word_timestamps=True, supports_diarization=True,
    supports_prompt=False, supports_keyterms=False,
    supported_languages=("zh", "yue", "en", "ja", "ko", "th", "vi", "id", "ms", "fil", "tl", "ar", "tr", "fr", "de",
                         "es", "it", "pt", "pl", "ru", "uk"),
    source_urls=("https://platform.minimax.io/docs/api-reference/speech-to-text",
                 "https://platform.minimax.io/docs/guides/speech-to-text"),
    notes="POST /v1/speech_to_text (paid accounts): an upload (no URL input) of up to 500 seconds and 50 MB; 20 "
          "languages or a mix; speakers always labelled with timestamps (verbose_json), sentences or words timed.",
)

_GEMINI_STT = ("https://ai.google.dev/gemini-api/docs/transcribe",
               "https://ai.google.dev/gemini-api/docs/models/gemini-transcribe-1")
_gemini_stt = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=2048 * _MIB,
    supported_input_formats=("wav", "mp3", "aiff", "aac", "ogg", "opus", "flac", "mpeg", "m4a", "webm"),
    supports_segment_timestamps=True, supports_word_timestamps=True, supports_diarization=True, max_speakers=8,
    supports_prompt=False, supports_keyterms=True, max_keyterms=1000, source_urls=_GEMINI_STT,
    notes="generateContent with audioTranscriptionConfig: 93 languages detected (code-switching included), every "
          "word timed, up to 8 speakers labelled on recordings of up to 15 minutes, up to 1,000 custom vocabulary "
          "terms. Up to 20 MB inline, else through the Files API (2 GB).",
)
_LIMITS["gemini-transcribe-1"] = replace(_gemini_stt, max_input_duration_seconds=8 * 3600,
    notes="Gemini Transcribe 1 (2026-12-10), Google's recommended model: up to 8 hours. " + _gemini_stt.notes)
_LIMITS["gemini-3.5-transcribe"] = replace(_gemini_stt, max_input_duration_seconds=3600,
    replacement="gemini-transcribe-1",
    notes="Gemini 3.5 Transcribe (2026-08-26), replaced by gemini-transcribe-1 with the same request: up to an "
          "hour, 30 minutes with timestamps or speakers. " + _gemini_stt.notes,
    source_urls=(*_GEMINI_STT, "https://ai.google.dev/gemini-api/docs/models/gemini-3.5-transcribe"))

# Vertex AI transcribes by asking a Gemini model (audio understanding), not with a transcription model of its own.
_vertex_stt = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=256 * _MIB,
    max_input_duration_seconds=2 * 3600,
    supported_input_formats=("aac", "flac", "mp3", "m4a", "mpeg", "mp4", "ogg", "opus", "pcm", "wav", "webm"),
    supports_segment_timestamps=True, supports_word_timestamps=False, supports_diarization=True,
    supports_prompt=True, supports_keyterms=True,
    source_urls=("https://docs.cloud.google.com/gemini/platform/models/capabilities/audio-understanding",),
    notes="A Gemini model asked to transcribe (structured JSON segments, audioTimestamp): speakers, context and key "
          "terms are instructions; no word timestamps. Up to 256 MB inline; the gateway takes up to two hours so the "
          "transcript fits the model's output. Priced by tokens (set a price in catalog.models).",
)
for _model in ("gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"):
    _MODALITY_LIMITS[(_model, "transcription")] = _vertex_stt

_AZURE_STT = ("https://learn.microsoft.com/en-us/azure/ai-services/speech-service/fast-transcription-create",
              "https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-services-quotas-and-limits")
_azure_stt = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=500 * _MIB,
    max_input_duration_seconds=5 * 3600,
    supported_input_formats=("wav", "mp3", "ogg", "opus", "flac", "wma", "aac", "amr", "webm"),
    supports_segment_timestamps=True, supports_word_timestamps=True, supports_diarization=True, max_speakers=35,
    supports_prompt=False, supports_keyterms=True, source_urls=_AZURE_STT,
    notes="Fast transcription (api-version 2025-10-15, paid S0 resources): an upload or a URL Azure fetches, up to "
          "500 MB and 5 hours; timed phrases and words, 2-35 speakers labelled, a phrase list; the language is a "
          "locale, detected when none is given.",
)
_LIMITS["azure-transcribe"] = replace(_azure_stt, notes="Azure Transcribe, the default model. " + _azure_stt.notes)
_LIMITS["azure-llm-speech"] = replace(_azure_stt, supports_prompt=True,
    notes="Azure LLM Speech (enhancedMode): 100+ languages detected; a prompt of up to 20,000 characters guides the "
          "transcript's form. " + _azure_stt.notes,
    source_urls=(*_AZURE_STT, "https://learn.microsoft.com/en-us/azure/ai-services/speech-service/llm-speech"))
_mai = replace(_azure_stt, max_speakers=None, supported_input_formats=("wav", "mp3", "flac", "ogg", "opus"),
               source_urls=(*_AZURE_STT,
                            "https://learn.microsoft.com/en-us/azure/ai-services/speech-service/mai-transcribe"))
_LIMITS["mai-transcribe-2.5"] = replace(_mai, max_keyterms=10000,
    notes="MAI-Transcribe-2.5 (preview, in fewer regions): 65 languages; WAV, MP3, FLAC or Ogg-Opus; key terms up to "
          "10,000 words; no speaker count. " + _azure_stt.notes)
_LIMITS["mai-transcribe-2"] = replace(_mai, max_keyterms=200,
    notes="MAI-Transcribe-2 (in fewer regions): 60 languages; WAV, MP3, FLAC or Ogg-Opus; up to 200 key terms; no "
          "speaker count. " + _azure_stt.notes)

# Model Studio speech recognition (checked 2026-12-17): short recordings (up to 5 minutes) in one call, long ones
# (up to 12 hours, 2 GB, read from a URL; inline ones go to 48-hour temporary storage) queued.
_MODEL_STUDIO_STT = ("https://help.aliyun.com/en/model-studio/non-realtime-speech-recognition-user-guide",
                     "https://help.aliyun.com/en/model-studio/qwen-audio-asr-http-api",
                     "https://help.aliyun.com/en/model-studio/qwen-audio-asr-filetrans-http-api")
_ms_formats = ("aac", "amr", "avi", "flac", "flv", "m4a", "mkv", "mov", "mp3", "mp4", "mpeg", "ogg", "opus", "wav",
               "webm", "wma", "wmv")
_ms_sync = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=100 * _MIB, max_input_duration_seconds=300,
    supported_input_formats=_ms_formats, supports_segment_timestamps=True, supports_word_timestamps=True,
    supports_diarization=False, supports_prompt=False, supports_keyterms=False, source_urls=_MODEL_STUDIO_STT,
    notes="One call (POST /services/aigc/multimodal-generation/generation): up to 5 minutes, timed sentences and words.",
)
_ms_queued = replace(_ms_sync, max_input_bytes=2048 * _MIB, max_input_duration_seconds=12 * 3600,
    supports_diarization=True, max_speakers=100,
    notes="Queued (POST /services/audio/asr/transcription, then /tasks/{id}): up to 12 hours and 2 GB read from a URL "
          "(an inline recording goes to 48-hour temporary storage first); timed sentences and words; speakers labelled "
          "on request (2-100).")
_LIMITS["qwen-audio-3.1-asr-flash"] = replace(_ms_sync, supports_diarization=True, supports_prompt=True,
    supports_keyterms=True, max_keyterms=2000,
    notes="Qwen-Audio 3.1 ASR (2026-09-21), Model Studio's recommended model: speakers labelled (the language hint is "
          "then ignored), context messages (a prompt of up to 2,000 characters) and instant hotwords. Priced by tokens. "
          + _ms_sync.notes)
_LIMITS["qwen-audio-3.0-asr-flash"] = replace(_ms_sync, supports_prompt=True, supports_keyterms=True, max_keyterms=2000,
    notes="Qwen-Audio 3.0 ASR (2026-07-30): context and instant hotwords. " + _ms_sync.notes)
_LIMITS["fun-asr-flash-2026-06-15"] = replace(_ms_sync, notes="Fun-ASR-Flash (2026-06-17). " + _ms_sync.notes,
    source_urls=(*_MODEL_STUDIO_STT,
                 "https://help.aliyun.com/en/model-studio/fun-asr-flash-recorded-speech-recognition-http-api"))
_LIMITS["qwen-audio-3.1-asr-flash-filetrans"] = replace(_ms_queued, supports_prompt=True, supports_keyterms=True,
    max_keyterms=2000, notes="Qwen-Audio 3.1 ASR FileTrans (2026-09-21): context and instant hotwords; priced by tokens. "
                             + _ms_queued.notes)
_LIMITS["qwen-audio-3.0-asr-flash-filetrans"] = replace(_ms_queued, supports_prompt=True, supports_keyterms=True,
    max_keyterms=2000, notes="Qwen-Audio 3.0 ASR FileTrans (2026-07-30): context and instant hotwords. "
                             + _ms_queued.notes)
_LIMITS["fun-asr"] = replace(_ms_queued, supports_keyterms=True, max_keyterms=2000,
    notes="Fun-ASR: instant hotwords. " + _ms_queued.notes,
    source_urls=(*_MODEL_STUDIO_STT,
                 "https://help.aliyun.com/en/model-studio/fun-asr-recorded-speech-recognition-http-api"))
for _model, _note in (("paraformer-v2", "Paraformer v2 (Beijing only). "),
                      ("paraformer-8k-v2", "Paraformer v2 for 8 kHz telephone audio (Beijing only). ")):
    _LIMITS[_model] = replace(_ms_queued, supported_languages=("zh", "en", "ja", "yue", "ko", "de", "fr", "ru"),
        notes=_note + _ms_queued.notes,
        source_urls=(*_MODEL_STUDIO_STT,
                     "https://help.aliyun.com/en/model-studio/paraformer-recorded-speech-recognition-restful-api"))
# Qwen3-ASR-Flash and its FileTrans retire on 2027-03-01 (notice of 2026-11-30); Qwen-Audio 3.1 ASR replaces them.
_QWEN3_ASR_RETIREMENT = dict(deprecated_on="2026-11-30", retired_on="2027-03-01")
_LIMITS["qwen3-asr-flash"] = replace(_ms_sync, max_input_bytes=10 * _MIB, supports_segment_timestamps=False,
    supports_word_timestamps=False, supports_prompt=True, replacement="qwen-audio-3.1-asr-flash",
    supported_input_formats=(*(f for f in _ms_formats if f not in ("m4a", "mov", "mp4")), "aiff"),
    **_QWEN3_ASR_RETIREMENT,
    notes="Qwen3-ASR-Flash: text only, up to 10 MB; context as a system message. Retires on 2027-03-01.",
    source_urls=(*_MODEL_STUDIO_STT, "https://help.aliyun.com/en/model-studio/qwen-asr-api-reference",
                 "https://help.aliyun.com/en/model-studio/model-depreciation"))
_LIMITS["qwen3-asr-flash-filetrans"] = replace(_ms_queued, supports_diarization=False, max_speakers=None,
    replacement="qwen-audio-3.1-asr-flash-filetrans", **_QWEN3_ASR_RETIREMENT,
    notes="Qwen3-ASR-Flash FileTrans: timed sentences and words, no speakers. Retires on 2027-03-01.",
    source_urls=(*_MODEL_STUDIO_STT, "https://help.aliyun.com/en/model-studio/qwen-asr-api-reference",
                 "https://help.aliyun.com/en/model-studio/model-depreciation"))

# Volcengine Doubao Speech file recognition (checked 2026-12-17; its own API key, model ids are resource ids) and Seed
# models on Ark asked to transcribe (the Ark key).
_DOUBAO_STT = ("https://docs.volcengine.com/docs/6561/2606791", "https://docs.volcengine.com/docs/6561/2606792",
               "https://docs.byteplus.com/en/docs/byteplusvoice/asraudiofilesubmittask")
_doubao = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=512 * _MIB,
    max_input_duration_seconds=5 * 3600,
    supported_input_formats=("wav", "mp3", "ogg", "opus", "aac", "m4a", "amr", "spx", "pcm"),
    supports_segment_timestamps=True, supports_word_timestamps=True, supports_diarization=True,
    supports_prompt=True, supports_keyterms=True, max_keyterms=5000, source_urls=_DOUBAO_STT,
    notes="Queued (/api/v3/auc/bigmodel/submit, then /query): a recording read from a URL, up to 5 hours and 512 MB; "
          "timed utterances and words; speakers, hotwords and context for Chinese and English speech. Priced in CNY.",
)
_LIMITS["volc.seedasr.auc"] = replace(_doubao, notes="Doubao Speech ASR 2.0 (Seed ASR 2.0). " + _doubao.notes)
_LIMITS["volc.bigasr.auc"] = replace(_doubao, notes="Doubao Speech ASR 1.0 (historical). " + _doubao.notes)
_LIMITS["volc.bigasr.auc_turbo"] = replace(_doubao, max_input_bytes=100 * _MIB, max_input_duration_seconds=2 * 3600,
    notes="Flash (/recognize/flash): answers at once, takes a URL or base64, up to 2 hours and 100 MB; no longer "
          "offered to new users. Priced in CNY.",
    source_urls=(*_DOUBAO_STT, "https://docs.volcengine.com/docs/zh/doubao-voice/recording-file-recognition-lite-http"))
_LIMITS["volc.seedasr.auc_turbo"] = replace(_LIMITS["volc.bigasr.auc_turbo"],
    notes="BytePlus Seed ASR 2.0 fast mode (voice.ap-southeast-1.bytepluses.com): a URL or base64, up to 2 hours and "
          "100 MB.",
    source_urls=("https://docs.byteplus.com/en/docs/byteplusvoice/asraudiofile-flash",))
_ark_stt = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=25 * _MIB, max_input_duration_seconds=7200,
    supported_input_formats=("mp3", "wav", "aac", "m4a"),
    supports_segment_timestamps=True, supports_word_timestamps=False, supports_diarization=True,
    supports_prompt=True, supports_keyterms=True,
    source_urls=("https://docs.volcengine.com/docs/zh/ark/audio-understanding",),
    notes="A Seed model on Ark asked to transcribe (/chat/completions, input_audio): up to 25 MB and 120 minutes of "
          "MP3, WAV, AAC or M4A; segments, speakers, context and key terms are instructions; no word timestamps. "
          "Priced by tokens in CNY.",
)
for _model in ("doubao-seed-2-2-turbo-261215", "doubao-seed-2-1-lite-260915", "doubao-seed-2-0-lite-260428",
               "doubao-seed-2-0-mini-260428"):
    _MODALITY_LIMITS[(_model, "transcription")] = _ark_stt

# OpenRouter routes transcriptions to other providers' models by author/slug; what each takes is in its catalogue
# (GET /api/v1/audio/transcriptions/models). A prompt reaches only the providers that honor it (OpenAI's here).
_OPENROUTER_STT = ("https://openrouter.ai/docs/guides/overview/multimodal/stt",
                   "https://openrouter.ai/api/v1/audio/transcriptions/models")
_openrouter_stt = ModelLimits(
    modality="transcription", input_modalities=(_AUDIO,), max_input_bytes=25 * _MIB,
    supports_segment_timestamps=False, supports_word_timestamps=False, supports_diarization=False,
    supports_prompt=False, supports_keyterms=False, source_urls=_OPENROUTER_STT,
    notes="Through OpenRouter (base64 audio of up to 25 MB; upstream providers time out after 60 s).",
)
for _model, _fields in (
    ("openai/gpt-transcribe", dict(supports_prompt=True, supports_keyterms=True, max_keyterms=1000)),
    ("openai/gpt-4o-transcribe", dict(supports_prompt=True, supports_keyterms=True, max_keyterms=1000,
                                      **_OPENAI_STT_RETIREMENT)),
    ("openai/gpt-4o-mini-transcribe", dict(supports_prompt=True, supports_keyterms=True, max_keyterms=1000,
                                           **_OPENAI_STT_RETIREMENT)),
    ("openai/whisper-1", dict(supports_prompt=True, supports_keyterms=True, max_keyterms=1000,
                              supports_segment_timestamps=True, supports_word_timestamps=True,
                              **_OPENAI_STT_RETIREMENT)),
    ("x-ai/grok-stt-2.0", dict(supports_keyterms=True, max_keyterms=100, supports_segment_timestamps=True,
                               supports_word_timestamps=True)),
    ("elevenlabs/scribe-v2", dict(supports_keyterms=True, max_keyterms=1000, supports_segment_timestamps=True,
                                  supports_word_timestamps=True, supports_diarization=True)),
    ("google/gemini-3.5-transcribe", dict(supports_keyterms=True, max_keyterms=1000)),
    ("deepgram/nova-3", dict(supports_keyterms=True, max_keyterms=1000, supports_diarization=True,
                             supports_segment_timestamps=None, supports_word_timestamps=None)),
    ("assemblyai/universal-3-6-pro", dict(supports_keyterms=True, max_keyterms=100, supports_segment_timestamps=True,
                                          supports_word_timestamps=True, supports_prompt=None)),
    ("mistralai/voxtral-mini-transcribe-3-0", dict(supports_keyterms=True, max_keyterms=1000,
                                                   supports_segment_timestamps=True, supports_word_timestamps=True)),
    ("microsoft/mai-transcribe-2.5", dict(supports_keyterms=True, max_keyterms=1000, supports_diarization=True,
                                          supports_segment_timestamps=True, supports_word_timestamps=True)),
):
    _LIMITS[_model] = replace(_openrouter_stt, **_fields)


def limits_for(model: str, modality: str) -> ModelLimits:
    """Return the limits catalogue entry for ``model``.

    Falls back to a maximally-permissive entry when the model has no explicit
    entry (e.g. an operator-pinned brand-new id), so routing never rejects a
    configured model purely for lacking documented limits. The modality is
    forced to the caller's requested modality in that fallback. An id served in two modalities has an entry per
    modality (``_MODALITY_LIMITS``).
    """
    entry = _MODALITY_LIMITS.get((model, modality)) or _LIMITS.get(model)
    if entry is None:
        return _permissive(modality)
    if entry.modality != modality:
        # An entry exists but for a different modality (e.g. an omni model id
        # listed under one modality). Return a permissive modality-correct view
        # rather than routing against the wrong modality's limits.
        return _permissive(modality)
    return entry


def is_catalogued(model: str) -> bool:
    """Whether the built-in catalogue has an entry for ``model`` (in any modality)."""
    return model in _LIMITS or any(name == model for name, _ in _MODALITY_LIMITS)


def builtin_limits() -> dict[str, ModelLimits]:
    """The built-in catalogue (a copy; :class:`mm_gateway.models.catalog.Catalog` merges overrides)."""
    return dict(_LIMITS)


__all__ = ["Lifecycle", "ModelLimits", "builtin_limits", "is_catalogued", "limits_for", "utc_today"]
