"""Auto-router — picks a backend+model when the request omits ``model``.

When a request sets ``model`` to ``auto`` (or omits it), the gateway cannot use
the registry's model-alias resolver. Instead it scores every model the usable
backends serve for the requested modality against the request's *input
profile* — the part modalities and roles present, the prompt length, the
output count, the requested dimensions/duration/fps — using the static limits
catalogue in :mod:`mm_gateway.models.limits`.

A model **fits** when every documented hard constraint is satisfied (e.g. an
image-input request must not route to a text-only image model; a 20 s video
must not route to a 8 s-ceiling model). Undocumented limits are *not*
constraints, so an operator-pinned brand-new model id still routes. Among the
fitting candidates the router prefers the one that satisfies the most optional
controls (native dimensions/duration/role support), then falls back to a
stable order (backend config order, then the provider's model-list order) so
the choice is deterministic and operator-controllable via key defaults/tags.
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field
from typing import Any

from mm_gateway.models.limits import ModelLimits
from mm_gateway.schemas.image import UnifiedImageRequest
from mm_gateway.schemas.music import UnifiedMusicRequest
from mm_gateway.schemas.video import UnifiedVideoRequest
from mm_gateway.schemas.audio import UnifiedAudioRequest, UnifiedVoiceDesignRequest, UnifiedVoiceRequest
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import UnifiedTranscriptionRequest

_TEXT = "text"
_IMAGE = "image"
_LYRICS = "lyrics"
_AUDIO = "audio"
_VIDEO = "video"


@dataclass
class RequestProfile:
    """The subset of a request the router scores against, per modality."""

    modality: str
    input_modalities: set[str] = field(default_factory=set)
    prompt_chars: int = 0
    # Speech: the UTF-8 size of the text, which some providers bill by (``per_utf8_byte``).
    prompt_bytes: int = 0
    # Image / video role flags.
    wants_image_input: bool = False
    wants_first_frame: bool = False
    wants_last_frame: bool = False
    wants_reference_video: bool = False
    wants_reference_audio: bool = False
    wants_continuation_audio: bool = False
    wants_reference_image: bool = False
    wants_lyrics: bool = False
    # Video: ``include_audio: true`` (native sound: dialogue, effects, music).
    wants_audio_output: bool = False
    # Video: ``edit`` or ``extend`` the first reference video (``None`` or ``generate``: a new video).
    operation: str | None = None
    # Numeric controls the router checks against documented ceilings.
    input_image_count: int = 0
    output_count: int | None = None
    width: int | None = None
    height: int | None = None
    size: str | None = None
    aspect_ratio: str | None = None
    resolution: str | None = None
    duration_seconds: float | None = None
    fps: int | None = None
    sample_rate_hz: int | None = None
    wants_voice_clone: bool = False
    # A voice made from a description (``POST /v1/voices/designs``).
    wants_voice_design: bool = False
    input_audio_count: int = 0
    file_format: str | None = None
    speed: float | None = None
    wants_instructions: bool = False
    # Speech: a seed, or a language to read the text in; a design's preview text.
    wants_seed: bool = False
    wants_language: bool = False
    wants_preview_text: bool = False
    # Transcription: the recording (length and size when known, container) and what the transcript should carry.
    input_audio_seconds: float | None = None
    input_audio_bytes: int | None = None
    input_format: str | None = None
    # Speech has timed words (``word``) too.
    timestamps: str | None = None
    wants_diarization: bool = False
    max_speakers: int | None = None
    wants_prompt: bool = False
    keyterm_count: int = 0
    language: str | None = None


def _image_profile(request: UnifiedImageRequest) -> RequestProfile:
    prompt = request.prompt() or ""
    image_count = len(request.input_images())
    modalities: set[str] = set()
    if prompt:
        modalities.add(_TEXT)
    if image_count:
        modalities.add(_IMAGE)
    width = request.width
    height = request.height
    if request.size:
        w, h = _parse_size(request.size)
        width = width or w
        height = height or h
    return RequestProfile(
        modality="image",
        input_modalities=modalities,
        prompt_chars=len(prompt),
        wants_image_input=image_count > 0,
        input_image_count=image_count,
        output_count=request.n,
        width=width, height=height,
        aspect_ratio=request.aspect_ratio or None,
    )


def _video_profile(request: UnifiedVideoRequest) -> RequestProfile:
    prompt = request.prompt() or ""
    modalities: set[str] = set()
    if prompt:
        modalities.add(_TEXT)
    first = request.first_image() is not None
    last = request.last_image() is not None
    ref_images = request.reference_images()
    ref_videos = request.reference_videos()
    ref_audios = request.reference_audios()
    if first or last or ref_images:
        modalities.add(_IMAGE)
    if ref_videos:
        modalities.add(_VIDEO)
    if ref_audios:
        modalities.add(_AUDIO)
    width = request.width
    height = request.height
    if request.size:
        w, h = _parse_size(request.size)
        width = width or w
        height = height or h
    return RequestProfile(
        modality="video",
        input_modalities=modalities,
        prompt_chars=len(prompt),
        wants_image_input=bool(first or last or ref_images),
        wants_first_frame=first,
        wants_last_frame=last,
        wants_reference_video=bool(ref_videos),
        wants_reference_audio=bool(ref_audios),
        wants_reference_image=bool(ref_images),
        wants_audio_output=bool(request.generate_audio),
        operation=request.operation,
        input_image_count=len([p for p in request.content
                               if getattr(p.root, "type", None) == "image_url"]),
        output_count=None,
        width=width, height=height,
        aspect_ratio=request.ratio or None,
        resolution=request.resolution or None,
        duration_seconds=request.duration,
        fps=request.fps,
    )


def _music_profile(request: UnifiedMusicRequest) -> RequestProfile:
    prompt = request.generation_prompt() or ""
    modalities: set[str] = set()
    if prompt:
        modalities.add(_TEXT)
    ref_audios = request.reference_audios()
    continuation = request.continuation_audio()
    ref_images = request.reference_images()
    # Lyrics is a *role* on the text channel, not a separate input modality:
    # every lyrics-capable model expresses it via ``supports_lyrics`` (checked
    # below), and several such models list ``input_modalities`` without
    # "lyrics" (e.g. music_v1, chirp-*). Adding it to the modality subset here
    # would wrongly veto them for any request that sets the ``lyrics`` field.
    if ref_audios or continuation:
        modalities.add(_AUDIO)
    if ref_images:
        modalities.add(_IMAGE)
    return RequestProfile(
        modality="music",
        input_modalities=modalities,
        prompt_chars=len(prompt),
        wants_lyrics=bool(request.lyrics),
        wants_reference_audio=bool(ref_audios),
        wants_continuation_audio=bool(continuation),
        wants_reference_image=bool(ref_images),
        output_count=request.n,
        duration_seconds=request.duration,
        sample_rate_hz=request.sample_rate_hz,
    )


def _transcription_profile(request: UnifiedTranscriptionRequest) -> RequestProfile:
    p = request.parameters
    return RequestProfile(
        modality="transcription", input_modalities={_AUDIO},
        input_audio_seconds=request.audio_seconds, input_audio_bytes=request.audio_bytes,
        input_format=RECORDING_EXTENSIONS.get(request.audio_mime or ""),
        timestamps=p.timestamps, wants_diarization=bool(p.diarization), max_speakers=p.max_speakers,
        wants_prompt=bool(p.prompt), keyterm_count=len(p.keyterms or ()), language=p.language,
    )


def profile_for(request: Any) -> RequestProfile:
    """Build the router input profile for media generation, voice cloning or transcription."""
    if isinstance(request, UnifiedTranscriptionRequest):
        return _transcription_profile(request)
    if isinstance(request, UnifiedVoiceRequest):
        # A prompt clip steers the clone; only the speaker's recordings count against the sample ceiling.
        return RequestProfile(modality="audio", input_modalities={_AUDIO},
                              wants_voice_clone=True, input_audio_count=len(request.sample_parts()))
    if isinstance(request, UnifiedVoiceDesignRequest):
        return RequestProfile(modality="audio", input_modalities={_TEXT}, wants_voice_design=True,
                              wants_preview_text=request.parameters.preview_text is not None)
    if isinstance(request, UnifiedAudioRequest):
        params = request.parameters
        return RequestProfile(modality="audio", input_modalities={_TEXT},
                              prompt_chars=len(request.text), prompt_bytes=len(request.text.encode("utf-8")),
                              file_format=params.file_format,
                              sample_rate_hz=params.sample_rate_hz, speed=params.speed,
                              wants_instructions=bool(params.instructions), wants_seed=params.seed is not None,
                              # A locale has its own rules (Azure takes nothing else): the adapter checks it.
                              wants_language=params.language is not None and "-" not in params.language,
                              timestamps=params.timestamps)
    if isinstance(request, UnifiedImageRequest):
        return _image_profile(request)
    if isinstance(request, UnifiedVideoRequest):
        return _video_profile(request)
    if isinstance(request, UnifiedMusicRequest):
        return _music_profile(request)
    raise TypeError(f"unsupported request type for auto-routing: {type(request).__name__}")


def _parse_size(size: str) -> tuple[int | None, int | None]:
    """Parse a ``"WxH"`` / ``"W*H"`` size into ints (None on failure)."""
    cleaned = size.replace("*", "x").lower()
    if "x" not in cleaned:
        return None, None
    left, _, right = cleaned.partition("x")
    try:
        return int(left), int(right)
    except ValueError:
        return None, None


@dataclass
class _Score:
    """A candidate model's routing score."""

    fits: bool
    optional_hits: int
    backend_index: int
    model_index: int


def _transcription_fits(profile: RequestProfile, limits: ModelLimits) -> tuple[bool, int]:
    """A recording fits a model unless it is documented to be too long, too large or of another container, or the
    model is documented to lack what the transcript should carry. Each documented capability asked for is a hit."""
    hits = 0
    if profile.input_audio_seconds is not None and limits.max_input_duration_seconds is not None \
            and profile.input_audio_seconds > limits.max_input_duration_seconds:
        return False, 0
    if profile.input_audio_bytes is not None and limits.max_input_bytes is not None \
            and profile.input_audio_bytes > limits.max_input_bytes:
        return False, 0
    if profile.input_format and limits.supported_input_formats \
            and profile.input_format not in limits.supported_input_formats:
        return False, 0
    if profile.language and limits.supported_languages:
        if profile.language.split("-", 1)[0].lower() not in limits.supported_languages:
            return False, 0
        hits += 1
    wants = [
        (profile.timestamps is not None, limits.supports_segment_timestamps),
        (profile.timestamps == "word", limits.supports_word_timestamps),
        (profile.wants_diarization, limits.supports_diarization),
        (profile.wants_prompt, limits.supports_prompt),
        (profile.keyterm_count > 0, limits.supports_keyterms),
    ]
    for wanted, supported in wants:
        if wanted and supported is False:
            return False, 0
        if wanted and supported:
            hits += 1
    if profile.max_speakers is not None and limits.max_speakers is not None \
            and profile.max_speakers > limits.max_speakers:
        return False, 0
    if limits.max_keyterms is not None and profile.keyterm_count > limits.max_keyterms:
        return False, 0
    return True, hits


def _fits(profile: RequestProfile, limits: ModelLimits) -> tuple[bool, int]:
    """Return ``(fits, optional_hits)`` for a profile against a model's limits.

    ``fits`` is True only when every documented hard constraint is satisfied.
    ``optional_hits`` counts satisfied optional controls (used to prefer models
    that natively honor the request's dimensions/duration/roles).
    """
    optional_hits = 0
    if profile.modality == "transcription":
        return _transcription_fits(profile, limits)
    if profile.wants_voice_clone:
        if limits.supports_voice_cloning is not True:
            return False, 0
        if limits.max_voice_samples is not None and profile.input_audio_count > limits.max_voice_samples:
            return False, 0
        # Speech text/output limits do not constrain a clone's input recordings.
        return True, 1
    if profile.wants_voice_design:
        # A description is not speech: the adapter's own preflight checks its length and the preview text's.
        if limits.supports_voice_design is not True \
                or (profile.wants_preview_text and limits.supports_preview_text is False):
            return False, 0
        return True, 1
    if profile.file_format and limits.supported_file_formats and profile.file_format not in limits.supported_file_formats:
        return False, 0
    for wanted, supported in (
        (profile.wants_instructions, limits.supports_instructions),
        (profile.wants_seed, limits.supports_seed),
        (profile.wants_language, limits.supports_language),
        (profile.timestamps == "word", limits.supports_word_timestamps),
    ):
        if wanted and supported is False:
            return False, 0
    if profile.speed is not None:
        if limits.min_speed is not None and profile.speed < limits.min_speed:
            return False, 0
        if limits.max_speed is not None and profile.speed > limits.max_speed:
            return False, 0
    # Input modalities: every modality the request carries must be accepted.
    # Empty ``input_modalities`` (e.g. the permissive fallback) means "no
    # constraint" — the model accepts any input the modality allows.
    if limits.input_modalities and profile.input_modalities:
        accepted = set(limits.input_modalities)
        if not profile.input_modalities <= accepted:
            return False, 0

    # Prompt length.
    if limits.max_prompt_chars is not None and profile.prompt_chars > limits.max_prompt_chars:
        return False, 0
    if limits.max_prompt_tokens is not None and profile.prompt_chars > limits.max_prompt_tokens * 4:
        # Rough chars->tokens guard (4 chars/token) only when no char ceiling
        # was documented; avoids routing a huge prompt to a token-capped model.
        return False, 0

    # Image-specific role support.
    if profile.wants_image_input:
        if limits.supports_image_to_image is False:
            return False, 0
        if limits.max_input_images is not None and profile.input_image_count > limits.max_input_images:
            return False, 0
        optional_hits += 1
    # A model that cannot work from the prompt alone (image-to-video or reference-only) needs its images.
    if limits.min_input_images is not None and profile.input_image_count < limits.min_input_images:
        return False, 0

    # Output count.
    if profile.output_count is not None and limits.max_output_count is not None:
        if profile.output_count > limits.max_output_count:
            return False, 0
        optional_hits += 1

    # Duration (video + music).
    if profile.duration_seconds is not None:
        if limits.max_duration_seconds is not None and profile.duration_seconds > limits.max_duration_seconds:
            return False, 0
        if limits.min_duration_seconds is not None and profile.duration_seconds < limits.min_duration_seconds:
            return False, 0
        optional_hits += 1

    # FPS.
    # A frame rate above the model's is no reason to pass it over: most backends have no field for it (best_effort.py)
    if profile.fps is not None and limits.max_fps is not None and profile.fps <= limits.max_fps:
        optional_hits += 1

    # Output geometry: explicit dimensions.
    longest = _longest_side(profile.width, profile.height, profile.size)
    if longest is not None and limits.max_output_longest_side is not None:
        if longest > limits.max_output_longest_side:
            return False, 0
        optional_hits += 1
    if profile.aspect_ratio and limits.aspect_ratios:
        if profile.aspect_ratio in limits.aspect_ratios:
            optional_hits += 1
        else:
            return False, 0

    # Editing or extending a video: only a model documented to do it, since any other would make a new video.
    if profile.operation == "edit" and limits.supports_video_edit is not True:
        return False, 0
    if profile.operation == "extend" and limits.supports_video_extension is not True:
        return False, 0

    # Video role flags.
    if profile.wants_first_frame and limits.supports_first_frame is False:
        return False, 0
    if profile.wants_last_frame and limits.supports_last_frame is False:
        return False, 0
    if profile.wants_reference_video and limits.supports_reference_video is False:
        return False, 0
    if profile.wants_reference_audio and limits.supports_reference_audio is False:
        return False, 0
    for flag in (profile.wants_first_frame, profile.wants_last_frame,
                 profile.wants_reference_video, profile.wants_reference_audio):
        if flag:
            optional_hits += 1
    # Native audio (video): never route an include_audio request to a model
    # documented as silent; prefer one documented to render sound.
    if profile.wants_audio_output:
        if limits.supports_audio_output is False:
            return False, 0
        if limits.supports_audio_output:
            optional_hits += 1

    # Music role flags (reference images apply to video too).
    if profile.wants_lyrics and limits.supports_lyrics is False:
        return False, 0
    if profile.wants_continuation_audio and limits.supports_continuation_audio is False:
        return False, 0
    if profile.wants_reference_image and limits.supports_reference_image is False:
        return False, 0
    if profile.sample_rate_hz is not None and limits.supported_sample_rates:
        if profile.sample_rate_hz not in limits.supported_sample_rates:
            return False, 0
        else:
            optional_hits += 1
    for flag in (profile.wants_lyrics, profile.wants_reference_audio,
                 profile.wants_continuation_audio, profile.wants_reference_image):
        if flag:
            optional_hits += 1

    return True, optional_hits


def longest_side(profile: RequestProfile) -> int | None:
    """The requested output's longest side in pixels (for size-tiered prices)."""
    side = _longest_side(profile.width, profile.height, profile.size)
    if side is None and profile.resolution:
        digits = "".join(ch for ch in profile.resolution if ch.isdigit())
        if profile.resolution.lower().endswith("k") and digits:
            return int(digits) * 960
        if digits:
            short = int(digits)
            return round(short * 16 / 9)
    return side


def output_pixels(profile: RequestProfile) -> int | None:
    """The requested image's width × height (for pixel-tiered prices); a ``2K``-style size as its square."""
    if profile.width and profile.height:
        return profile.width * profile.height
    if profile.size:
        w, h = _parse_size(profile.size)
        if w and h:
            return w * h
        tier = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*k\s*", profile.size.lower())
        if tier:
            side = round(float(tier.group(1)) * 1024)
            return side * side
    return None


def _longest_side(width: int | None, height: int | None, size: str | None) -> int | None:
    sides = [s for s in (width, height) if s]
    if size:
        w, h = _parse_size(size)
        if w:
            sides.append(w)
        if h:
            sides.append(h)
    return max(sides) if sides else None


def score(profile: RequestProfile, limits: ModelLimits, *, backend_index: int,
          model_index: int) -> _Score:
    fits, optional_hits = _fits(profile, limits)
    return _Score(fits=fits, optional_hits=optional_hits,
                  backend_index=backend_index, model_index=model_index)


def best(scores: list[_Score]) -> _Score | None:
    """Pick the best score: fit > most optional hits > stable backend/model order."""
    fitting = [s for s in scores if s.fits]
    if not fitting:
        return None
    fitting.sort(key=lambda s: (-s.optional_hits, s.backend_index, s.model_index))
    return fitting[0]


__all__ = ["RequestProfile", "best", "longest_side", "profile_for", "score"]
