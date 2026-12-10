"""Best effort (docs/design/unification.md#best-effort): what a backend cannot carry is said in what it can.

A backend has fewer fields than the unified request. Once per routing attempt, on that attempt's own copy of the
request, a parameter the backend lacks is merged into the prompt when words can honestly ask for it, moved to the
nearest value the model takes when it is out of range, and otherwise logged as dropped. Never lost in silence.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from math import gcd
from typing import Any

from mm_gateway.schemas.image import ImageContentPart
from mm_gateway.schemas.image import text_part as image_text_part
from mm_gateway.schemas.music import MusicContentPart
from mm_gateway.schemas.music import text_part as music_text_part
from mm_gateway.schemas.video import VideoContentPart
from mm_gateway.schemas.video import text_part as video_text_part


@dataclass(frozen=True)
class Adjustment:
    parameter: str
    action: str  # merged, translated or dropped
    detail: str = ""


# What each backend family's outgoing body carries, by modality, in the unified request's field names. Dimensions and
# durations are not listed: every family takes them in some form, and out-of-range values are translated below.
BEST_EFFORT_NATIVE: dict[str, dict[str, frozenset[str]]] = {
    "image": {
        # Seedream 4.0-5.5 have no seed or guidance_scale (Seedream 3.0's, offline since 2026-05-11)
        "seedream": frozenset({"watermark", "response_format", "output_format", "input_images"}),
        "dashscope-generation": frozenset({"negative_prompt", "n", "seed", "watermark", "input_images"}),
        "dashscope-synthesis": frozenset({"negative_prompt", "n", "seed", "watermark", "input_images"}),
        "openai": frozenset({"n", "quality", "style", "response_format", "output_format", "output_compression",
                             "background", "input_images"}),
        "imagen": frozenset({"negative_prompt", "n", "seed", "guidance_scale", "output_format", "output_compression",
                             "watermark"}),
        "gemini": frozenset({"input_images", "seed"}),
        "gemini-vertex": frozenset({"input_images", "seed", "output_format", "output_compression"}),
        "xai": frozenset({"n", "response_format"}),
        "flux": frozenset({"input_images"}),
        "stability": frozenset({"negative_prompt", "style", "seed", "guidance_scale", "num_inference_steps",
                                "response_format", "output_format", "strength", "input_images"}),
        "openrouter": frozenset({"n", "quality", "seed", "output_format", "output_compression", "background",
                                 "input_images"}),
        "vidu": frozenset({"seed", "input_images"}),
    },
    "video": {
        "seedance": frozenset({"seed", "generate_audio", "camera_fixed", "watermark", "return_last_frame",
                               "frame_count"}),
        # Seed, camera_fixed and frames are Seedance 1.0 parameters (ModelArk's video API lists only 1.0 pro for them)
        "seedance-2": frozenset({"generate_audio", "watermark", "return_last_frame"}),
        "wan3": frozenset({"seed", "generate_audio", "watermark", "prompt_extend"}),
        # HappyWan has no seed or prompt rewriting; it returns the last frame and writes mp4 or mov on request
        "happywan": frozenset({"generate_audio", "watermark", "return_last_frame", "output_format"}),
        "happyhorse": frozenset({"seed", "watermark"}),
        "wan2.7-i2v": frozenset({"negative_prompt", "seed", "watermark", "prompt_extend"}),
        "dashscope-sdk": frozenset({"negative_prompt", "seed", "prompt_extend", "watermark"}),
        "sora": frozenset(),
        "veo-vertex": frozenset({"negative_prompt", "seed", "generate_audio", "prompt_extend", "fps"}),
        "veo-gemini": frozenset({"negative_prompt", "prompt_extend"}),
        "omni": frozenset(),
        "xai": frozenset({"generate_audio"}),
        "svd": frozenset({"seed", "guidance_scale", "motion_intensity", "output_format"}),
        "minimax": frozenset(),
        "openrouter": frozenset({"seed", "generate_audio"}),
        # Vidu, by what a model's surfaces document (providers/vidu.py best_effort_family): Q1 adds a watermark and
        # movement amplitude (motion intensity), Vidu 2.0 has movement but no audio switch, and viduq3-mix, -ad and
        # viduq2-pro-fast have no audio switch. Where one surface of a model lacks a field its family carries (Q2's
        # first-last frames have no audio switch), the adapter drops the value and logs it.
        "vidu": frozenset({"seed", "generate_audio"}),
        "vidu-q1": frozenset({"seed", "generate_audio", "watermark", "motion_intensity"}),
        "vidu2.0": frozenset({"seed", "motion_intensity"}),
        "vidu-no-audio-switch": frozenset({"seed"}),
    },
    "music": {
        "mureka": frozenset({"negative_prompt"}),
        "udioapi": frozenset({"negative_prompt"}),
        "lyria": frozenset({"negative_prompt"}),
        "other": frozenset(),
    },
}

_MUSIC_OTHER = {"minimax", "elevenlabs", "acestep"}
_SAME_NAME = {
    "image": {"openai", "xai", "flux", "stability", "openrouter", "vidu"},
    "video": {"xai", "minimax", "openrouter"},
}


def family_of(provider: str | None, model: str | None, modality: str) -> str | None:
    """The row of ``BEST_EFFORT_NATIVE`` a backend and model use; None when it is not known (a plugin's, say)."""
    model = (model or "").lower()
    if provider in _SAME_NAME.get(modality, ()):
        return provider
    if modality == "image":
        if provider == "volcengine":
            return "seedream"
        if provider == "dashscope":
            from mm_gateway.providers.dashscope import DashScopeProvider  # noqa: PLC0415 (its SDK is heavy)

            return "dashscope-generation" if DashScopeProvider._is_generation_model(model) else "dashscope-synthesis"
        if provider in ("google", "vertex"):
            if model.startswith("imagen"):
                return "imagen"
            return "gemini-vertex" if provider == "vertex" else "gemini"
    elif modality == "video":
        if provider == "volcengine":
            return "seedance-2" if "seedance-2" in model else "seedance"
        if provider == "dashscope":
            if model.startswith("wan3"):
                return "wan3"
            if model.startswith("happywan"):
                return "happywan"
            if model.startswith("happyhorse"):
                return "happyhorse"
            return "wan2.7-i2v" if model.startswith("wan2.7-i2v") else "dashscope-sdk"
        if provider == "openai":
            return "sora"
        if provider in ("google", "vertex"):
            if model.startswith("gemini-omni"):
                return "omni"
            return "veo-vertex" if provider == "vertex" else "veo-gemini"
        if provider == "stability":
            return "svd"
        if provider == "vidu":
            from mm_gateway.providers.vidu import best_effort_family  # noqa: PLC0415 (adapters load on demand)

            return best_effort_family(model)
    elif modality == "music":
        if provider in ("mureka", "udioapi"):
            return provider
        if provider in ("google", "vertex"):
            return "lyria"
        if provider in _MUSIC_OTHER:
            return "other"
    return None


def _avoid(value: str, prompt: str) -> str:
    """``Avoid: …`` for the terms the prompt does not already say."""
    terms = [t.strip() for t in re.split(r"[,;，；]", value) if t.strip()]
    # Whole words: a prompt that says "texture" has not said "text"
    fresh = [t for t in terms if not re.search(rf"(?<!\w){re.escape(t)}(?!\w)", prompt, flags=re.IGNORECASE)]
    return f"Avoid: {', '.join(fresh)}." if fresh else ""


def _background(value: Any, _prompt: str) -> str:
    if value == "transparent":
        return "On a plain background of one flat colour, with nothing behind the subject."
    return "" if value in ("auto", "opaque") else f"Background: {value}."


def _motion(value: Any, _prompt: str) -> str:
    return "Subtle motion." if value < 85 else "Moderate motion." if value < 170 else "Strong, energetic motion."


def _silent(value: Any, _prompt: str) -> str:
    return "" if value else "Silent: no dialogue, music or sound effects."


@dataclass(frozen=True)
class _Parameter:
    field: str
    words: Callable[[Any, str], str] | None = None
    # A value that asks for nothing, so nothing is lost when a backend has no field for it
    asks_nothing: tuple[Any, ...] = ()


_PARAMETERS: dict[str, tuple[_Parameter, ...]] = {
    "image": (
        _Parameter("negative_prompt", _avoid, ("",)),
        _Parameter("style", lambda v, _: f"Style: {v}."),
        _Parameter("background", _background),
        _Parameter("n", None, (1,)),
        _Parameter("quality"),
        _Parameter("seed"),
        _Parameter("guidance_scale"),
        _Parameter("num_inference_steps"),
        _Parameter("strength"),
        _Parameter("watermark"),
        _Parameter("response_format"),
        _Parameter("output_format"),
        _Parameter("output_compression"),
    ),
    "video": (
        _Parameter("negative_prompt", _avoid, ("",)),
        _Parameter("camera_fixed", lambda v, _: "The camera stays fixed: no pan, tilt, zoom or dolly.", (False,)),
        _Parameter("motion_intensity", _motion),
        _Parameter("generate_audio"),
        _Parameter("fps"),
        _Parameter("seed"),
        _Parameter("watermark"),
        _Parameter("prompt_extend"),
        _Parameter("return_last_frame", None, (False,)),
        _Parameter("guidance_scale"),
        _Parameter("frame_count"),
        _Parameter("output_format"),
    ),
    "music": (_Parameter("negative_prompt", _avoid, ("",)),),
}

_TEXT_PART: dict[str, Callable[[str], Any]] = {
    "image": lambda text: ImageContentPart(image_text_part(text)),
    "video": lambda text: VideoContentPart(video_text_part(text)),
    "music": lambda text: MusicContentPart(music_text_part(text)),
}


def _ratio_of(request: Any) -> str | None:
    explicit = getattr(request, "aspect_ratio", None) or getattr(request, "ratio", None)
    if explicit:
        return explicit
    width, height = getattr(request, "width", None), getattr(request, "height", None)
    if not width or not height:
        return None
    divisor = gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def _value_of(ratio: str) -> float | None:
    match = re.fullmatch(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)", ratio)
    return float(match.group(1)) / float(match.group(2)) if match and float(match.group(2)) else None


def _translate(request: Any, modality: str, limits: Any, updates: dict[str, Any], out: list[Adjustment]) -> None:
    """Values outside what the model takes, moved to the nearest it does, from the limits catalogue."""
    if modality == "video" and request.duration is not None and request.duration >= 0:
        low, high = limits.min_duration_seconds, limits.max_duration_seconds
        duration = request.duration
        if low is not None:
            duration = max(duration, low)
        if high is not None:
            duration = min(duration, high)
        if duration != request.duration:
            updates["duration"] = duration
            out.append(Adjustment("duration", "translated", f"{request.duration:g} s to {duration:g} s"))
    ratios = {r: v for r in (limits.aspect_ratios or ()) if (v := _value_of(r)) is not None}
    wanted = _ratio_of(request)
    value = _value_of(wanted) if wanted else None
    if ratios and value is not None and wanted not in ratios:
        nearest = min(ratios, key=lambda r: abs(ratios[r] - value))
        updates["ratio" if modality == "video" else "aspect_ratio"] = nearest
        out.append(Adjustment("aspect_ratio", "translated", f"{wanted} to {nearest}"))


def adapt_request(request: Any, provider: str | None, modality: str, limits: Any) -> tuple[Any, list[Adjustment]]:
    """``request`` as this backend can carry it, and what was changed. The request passed in is never modified."""
    family = family_of(provider, getattr(request, "model", None), modality)
    if family is None:
        return request, []
    native = BEST_EFFORT_NATIVE[modality][family]
    prompt = request.prompt() or ""
    updates: dict[str, Any] = {}
    out: list[Adjustment] = []
    # An output count the backend has no field for: run it that many times and merge what comes back
    if modality == "image" and "n" not in native and (request.n or 1) > 1:
        updates.update(n=None, fan_out=request.n)
        out.append(Adjustment("n", "translated", f"{request.n} generations, merged"))
    # A count of frames the backend has no field for: the seconds they last, when the frame rate is known
    if modality == "video" and "frame_count" not in native and request.frame_count and request.duration is None:
        fps = request.fps or limits.max_fps
        if fps:
            request = request.model_copy(update={"duration": round(request.frame_count / fps, 2), "frame_count": None})
            updates.update(duration=request.duration, frame_count=None)
            out.append(Adjustment("frame_count", "translated", f"{request.duration:g} s at {fps} fps"))
    sentences: list[tuple[str, str]] = []
    for parameter in _PARAMETERS[modality]:
        value = updates.get(parameter.field, getattr(request, parameter.field, None))
        if value is None or parameter.field in native or value in parameter.asks_nothing:
            continue
        words = parameter.words
        # A switch for sound can be said only to a model that makes sound
        if parameter.field == "generate_audio" and limits.supports_audio_output:
            words = _silent
        said = words(value, prompt) if words else None
        if said is None:
            out.append(Adjustment(parameter.field, "dropped"))
            continue
        updates[parameter.field] = None
        if said:
            sentences.append((parameter.field, said))
        else:
            out.append(Adjustment(parameter.field, "merged", "nothing to add"))
    if modality == "image" and "input_images" not in native and request.input_images():
        out.append(Adjustment("input_images", "dropped", f"{len(request.input_images())} image(s)"))
    # HappyWan's extension continues its video and takes nothing else ("extend only supports reference_video",
    # although the API's media table lists images and audio with it): frames, reference images and audio are left out
    if modality == "video" and family == "happywan" and getattr(request, "operation", None) == "extend":
        kept = [part for part in request.content
                if getattr(getattr(part, "root", part), "type", None) not in ("image_url", "audio_url")]
        if len(kept) < len(request.content):
            out.append(Adjustment("input", "dropped", f"{len(request.content) - len(kept)} image or audio part(s): "
                                                      "an extension takes only its video"))
            request = request.model_copy(update={"content": kept})
            updates["content"] = kept
    # What is merged gives way to the model's limit; the client's own prompt never does
    room = None if not limits.max_prompt_chars else limits.max_prompt_chars - len(prompt)
    merged: list[str] = []
    for field, sentence in sentences:
        if room is not None:
            if len(sentence) + 1 > room:
                cut = sentence[: max(room - 2, 0)].rsplit(" ", 1)[0].rstrip(",:; ")
                if len(cut) < 8:
                    out.append(Adjustment(field, "dropped", "no room in the prompt"))
                    continue
                sentence = f"{cut}."
                out.append(Adjustment(field, "translated", f"cut to {len(sentence)} characters"))
            room -= len(sentence) + 1
        merged.append(sentence)
        out.append(Adjustment(field, "merged", sentence[:160]))
    if merged:
        updates["content"] = [*request.content, _TEXT_PART[modality](" ".join(merged))]
    _translate(request, modality, limits, updates, out)
    return (request.model_copy(update=updates) if updates else request), out
