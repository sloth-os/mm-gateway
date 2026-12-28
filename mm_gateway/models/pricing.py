"""Static, provider-neutral price catalogue (USD) used by auto mode's cost control.

Prices sit next to the limits catalogue (:mod:`mm_gateway.models.limits`) and
follow the same rules: only values published on a provider's official pricing
page are built in, each with ``source_urls`` and the date it was checked
(``as_of``). Operators set or override any price in configuration
(``catalog.models.<id>.price``) — a contract price, a reseller's price, or the
cost of a self-hosted model — so routing by cost and budgets never depend on
this table being complete. A model without a price is *unpriced*: its estimate
is ``None`` (docs/design/auto-mode.md#prices-and-estimates).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mm_gateway.models.limits import ModelLimits

# The routing record's private member that keeps a video's billing rates (the task resource leaves it out).
COST_RATES_KEY = "_cost_rates"

# Defaults used when a request leaves the quantity open.
DEFAULT_VIDEO_SECONDS = 5.0
DEFAULT_MUSIC_SECONDS = 30.0


@dataclass(frozen=True)
class PriceTier:
    """A per-second price that applies up to an output size (longest side, px)."""

    max_longest_side: int
    per_second: float


@dataclass(frozen=True)
class ImageTier:
    """A per-image price that applies up to an output's total pixels (width × height)."""

    max_pixels: int
    per_image: float


def _second_tier(tiers: tuple[PriceTier, ...], longest_side: int | None) -> float | None:
    """The first tier covering ``longest_side`` (the smallest when the size is open), else the last."""
    if not tiers:
        return None
    ordered = sorted(tiers, key=lambda t: t.max_longest_side)
    if longest_side is None:
        return ordered[0].per_second
    for tier in ordered:
        if longest_side <= tier.max_longest_side:
            return tier.per_second
    return ordered[-1].per_second


@dataclass(frozen=True)
class ModelPrice:
    """One model's list price. Every field is optional; ``None`` = not charged that way.

    Output seconds are priced by ``per_second`` or the size tier of ``per_second_tiers``; seconds of *input*
    video (an edit's, an extension's or a reference video) by ``per_input_second`` or ``per_input_second_tiers``,
    whose tiers follow the *output's* size as the providers bill it. Images by ``per_image`` or the pixel tier of
    ``per_image_tiers``, plus ``per_input_image`` for each image the request sends. Speech by the characters of its
    text (``per_character``) or by its UTF-8 bytes (``per_utf8_byte``), as the provider bills it. A transcription by
    the seconds of its recording (``per_input_second``).
    """

    per_second: float | None = None
    per_second_tiers: tuple[PriceTier, ...] = ()
    per_input_second: float | None = None
    per_input_second_tiers: tuple[PriceTier, ...] = ()
    per_image: float | None = None
    per_image_tiers: tuple[ImageTier, ...] = ()
    per_input_image: float | None = None
    per_request: float | None = None
    per_character: float | None = None
    # Speech billed by the size of its text (Fish Audio): USD per UTF-8 byte of the input.
    per_utf8_byte: float | None = None
    per_clone: float | None = None
    # A voice designed from a description (``POST /v1/voices/designs``), complete like ``per_clone``.
    per_design: float | None = None
    currency: str = "USD"
    as_of: str = ""
    source_urls: tuple[str, ...] = field(default=())

    @property
    def priced(self) -> bool:
        return any(v is not None for v in (self.per_second, self.per_image, self.per_request,
                                           self.per_character, self.per_utf8_byte, self.per_clone, self.per_design,
                                           self.per_input_second, self.per_input_image)) \
            or bool(self.per_second_tiers or self.per_image_tiers or self.per_input_second_tiers)

    def rate_for(self, longest_side: int | None) -> float | None:
        """The per-second rate for an output whose longest side is ``longest_side``."""
        if self.per_second_tiers:
            return _second_tier(self.per_second_tiers, longest_side)
        return self.per_second

    def input_rate_for(self, longest_side: int | None) -> float | None:
        """The rate of a second of input video, for an output whose longest side is ``longest_side``."""
        if self.per_input_second_tiers:
            return _second_tier(self.per_input_second_tiers, longest_side)
        return self.per_input_second

    def image_price_for(self, pixels: int | None) -> float | None:
        """The price of one output image of ``pixels`` (width × height); the smallest tier when the size is open."""
        if self.per_image_tiers:
            ordered = sorted(self.per_image_tiers, key=lambda t: t.max_pixels)
            if pixels is None:
                return ordered[0].per_image
            for tier in ordered:
                if pixels <= tier.max_pixels:
                    return tier.per_image
            return ordered[-1].per_image
        return self.per_image

    def to_public_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"currency": self.currency}
        for key in ("per_second", "per_input_second", "per_image", "per_input_image", "per_request",
                    "per_character", "per_utf8_byte", "per_clone", "per_design"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        for key in ("per_second_tiers", "per_input_second_tiers"):
            tiers = getattr(self, key)
            if tiers:
                out[key] = [{"max_longest_side": t.max_longest_side, "per_second": t.per_second} for t in tiers]
        if self.per_image_tiers:
            out["per_image_tiers"] = [{"max_pixels": t.max_pixels, "per_image": t.per_image}
                                      for t in self.per_image_tiers]
        if self.as_of:
            out["as_of"] = self.as_of
        return out

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "ModelPrice":
        """Build a price from a configuration mapping (validated, USD only)."""
        allowed = {"per_second", "per_second_tiers", "per_input_second", "per_input_second_tiers", "per_image",
                   "per_image_tiers", "per_input_image", "per_request", "per_character", "per_utf8_byte",
                   "per_clone", "per_design",
                   "currency", "as_of"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown price field(s): {', '.join(sorted(unknown))}")
        currency = str(raw.get("currency") or "USD").upper()
        if currency != "USD":
            raise ValueError("prices must be in USD")

        def amount(name: str) -> float | None:
            value = raw.get(name)
            if value is None:
                return None
            number = float(value)
            if number < 0:
                raise ValueError(f"{name} must not be negative")
            return number

        def second_tiers(name: str) -> tuple[PriceTier, ...]:
            tiers = []
            for tier in raw.get(name) or []:
                side = int(tier["max_longest_side"])
                rate = float(tier["per_second"])
                if side <= 0 or rate < 0:
                    raise ValueError(f"{name} need a positive max_longest_side and a non-negative per_second")
                tiers.append(PriceTier(max_longest_side=side, per_second=rate))
            return tuple(tiers)

        image_tiers = []
        for tier in raw.get("per_image_tiers") or []:
            pixels = int(tier["max_pixels"])
            price = float(tier["per_image"])
            if pixels <= 0 or price < 0:
                raise ValueError("per_image_tiers need a positive max_pixels and a non-negative per_image")
            image_tiers.append(ImageTier(max_pixels=pixels, per_image=price))
        return cls(
            per_second=amount("per_second"),
            per_second_tiers=second_tiers("per_second_tiers"),
            per_input_second=amount("per_input_second"),
            per_input_second_tiers=second_tiers("per_input_second_tiers"),
            per_image=amount("per_image"),
            per_image_tiers=tuple(image_tiers),
            per_input_image=amount("per_input_image"),
            per_request=amount("per_request"),
            per_character=amount("per_character"),
            per_utf8_byte=amount("per_utf8_byte"),
            per_clone=amount("per_clone"),
            per_design=amount("per_design"),
            as_of=str(raw.get("as_of") or ""),
        )


_GEMINI_PRICING = ("https://ai.google.dev/gemini-api/docs/pricing",)
_MODELARK_PRICING = ("https://docs.byteplus.com/en/docs/modelark/model-pricing",)
_MODEL_STUDIO_PRICING = ("https://www.alibabacloud.com/help/en/model-studio/model-pricing",)


def _resolution_tiers(p480: float, p720: float, p1080: float) -> tuple[PriceTier, ...]:
    """Per-second tiers of a 480P/720P/1080P price list, by the output's longest side."""
    return (PriceTier(854, p480), PriceTier(1280, p720), PriceTier(1920, p1080))

_PRICES: dict[str, ModelPrice] = {
    # Veo 3.1 (Gemini API): per second of generated video, audio included.
    "veo-3.1-generate-preview": ModelPrice(
        per_second_tiers=(PriceTier(1920, 0.40), PriceTier(3840, 0.60)),
        as_of="2026-10-01", source_urls=_GEMINI_PRICING,
    ),
    "veo-3.1-fast-generate-preview": ModelPrice(
        per_second_tiers=(PriceTier(1280, 0.10), PriceTier(1920, 0.12), PriceTier(3840, 0.30)),
        as_of="2026-10-01", source_urls=_GEMINI_PRICING,
    ),
    "veo-3.1-lite-generate-preview": ModelPrice(
        per_second_tiers=(PriceTier(1280, 0.05), PriceTier(1920, 0.08)),
        as_of="2026-10-01", source_urls=_GEMINI_PRICING,
    ),
    # Gemini 2.5 Flash Image (standard tier): per output image.
    "gemini-2.5-flash-image": ModelPrice(
        per_image=0.039, as_of="2026-10-01", source_urls=_GEMINI_PRICING,
    ),
    # Lyria (standard tier): a flat price per generated song or 30-second clip.
    "lyria-3.5": ModelPrice(per_request=0.08, as_of="2026-10-29", source_urls=_GEMINI_PRICING),
    "lyria-3-pro-preview": ModelPrice(per_request=0.08, as_of="2026-10-29", source_urls=_GEMINI_PRICING),
    "lyria-3-clip-preview": ModelPrice(per_request=0.04, as_of="2026-10-29", source_urls=_GEMINI_PRICING),
    # Seedream on ModelArk (BytePlus's dola-seedream-* ids for the same model versions): each input image, and each
    # output image by its total pixels (P ≤ 1536² × 1.05², ≤ 2048² × 1.05², ≤ 2880²).
    "doubao-seedream-5-5-261028": ModelPrice(
        per_input_image=0.008,
        per_image_tiers=(ImageTier(2_601_123, 0.020), ImageTier(4_624_220, 0.035), ImageTier(8_294_400, 0.079)),
        as_of="2026-12-11", source_urls=_MODELARK_PRICING,
    ),
    "doubao-seedream-5-0-flash-260915": ModelPrice(
        per_image=0.018, as_of="2026-12-11", source_urls=_MODELARK_PRICING,
    ),
    # HappyWan and Wan 3.0 on Model Studio (International, Singapore): seconds of output video and of input video
    # (an edit's or extension's source, a reference video), both priced by the output's resolution. 480P is the
    # longest side the router gives a 480P request (853) or a 16:9 480P size (848, 832).
    "happywan": ModelPrice(
        per_second_tiers=_resolution_tiers(0.05, 0.10, 0.20),
        per_input_second_tiers=_resolution_tiers(0.05, 0.10, 0.20),
        as_of="2026-12-11", source_urls=_MODEL_STUDIO_PRICING,
    ),
    "happywan-prime": ModelPrice(
        per_second_tiers=_resolution_tiers(0.068, 0.14, 0.28),
        per_input_second_tiers=_resolution_tiers(0.0408, 0.084, 0.168),
        as_of="2026-12-11", source_urls=_MODEL_STUDIO_PRICING,
    ),
    "wan3.0-video": ModelPrice(
        per_second_tiers=_resolution_tiers(0.05, 0.10, 0.20),
        per_input_second_tiers=_resolution_tiers(0.05, 0.10, 0.20),
        as_of="2026-12-11", source_urls=_MODEL_STUDIO_PRICING,
    ),
    "wan3.0-video-prime": ModelPrice(
        per_second_tiers=_resolution_tiers(0.068, 0.14, 0.28),
        per_input_second_tiers=_resolution_tiers(0.068, 0.14, 0.28),
        as_of="2026-12-11", source_urls=_MODEL_STUDIO_PRICING,
    ),
}
# The ctaigw aggregator's name for Seedream 5.5 (models/limits.py has the same alias).
_PRICES["doubao-seedream-5.5"] = _PRICES["doubao-seedream-5-5-261028"]
# MiniMax speech (pay-as-you-go): characters of synthesized text, by model tier; a rapid clone costs $1.5 and a
# designed voice $3, both charged when the voice is first used for synthesis (preview text is billed separately at
# speech rates). speech-01 has no published price.
_MINIMAX_PRICING = ("https://platform.minimax.io/docs/pricing/overview",)
_PRICES["minimax-voice-design"] = ModelPrice(per_design=3.0, as_of="2026-12-14", source_urls=_MINIMAX_PRICING)
for _model, _per_million in (("speech-2.8-hd", 100.0), ("speech-2.8-turbo", 60.0), ("speech-2.6-hd", 100.0),
                             ("speech-2.6-turbo", 60.0), ("speech-02-hd", 100.0), ("speech-02-turbo", 60.0)):
    _PRICES[_model] = ModelPrice(per_character=_per_million / 1_000_000, per_clone=1.5,
                                 per_design=_PRICES["minimax-voice-design"].per_design,
                                 as_of="2026-12-14", source_urls=_MINIMAX_PRICING)
# The ctaigw aggregator's names for speech-2.8 (models/limits.py has the same aliases).
for _model in ("speech-2.8-hd", "speech-2.8-turbo"):
    _PRICES[f"minimax-{_model}"] = _PRICES[_model]
# Fish Audio (pay-as-you-go): speech by the UTF-8 bytes of its text (drama-3's $10 launch price ended 2026-12-14);
# voice design $0.01 a successful request. The price list bills no voice model creation (POST /model), so a clone
# costs nothing and a designed voice its design request (checked 2026-12-14).
_FISH_PRICING = ("https://docs.fish.audio/developer-guide/models-pricing/pricing-and-rate-limits",)
_PRICES["voice-design-1"] = ModelPrice(per_design=0.01, as_of="2026-12-14", source_urls=_FISH_PRICING)
for _model, _per_million in (("s3-pro", 15.0), ("s3-pro-free", 0.0), ("drama-3", 50.0), ("s2.1-pro", 15.0),
                             ("s2-pro", 15.0), ("s1", 15.0)):
    _PRICES[_model] = ModelPrice(per_utf8_byte=_per_million / 1_000_000, per_clone=0.0,
                                 per_design=_PRICES["voice-design-1"].per_design,
                                 as_of="2026-12-14", source_urls=_FISH_PRICING)


# Transcription list prices (USD, checked 2026-12-17), per second of recording.
_TRANSCRIPTION_PRICES = {
    # OpenAI: gpt-transcribe and whisper-1 per minute; the gpt-4o models are billed by tokens, priced here at
    # OpenAI's own per-minute estimates of them.
    ("https://developers.openai.com/api/docs/pricing",): {
        "gpt-transcribe": 0.0045 / 60, "whisper-1": 0.006 / 60, "gpt-4o-transcribe": 0.006 / 60,
        "gpt-4o-transcribe-diarize": 0.006 / 60, "gpt-4o-mini-transcribe": 0.003 / 60,
        "gpt-4o-mini-transcribe-2025-12-15": 0.003 / 60, "gpt-4o-mini-transcribe-2025-03-20": 0.003 / 60,
    },
    # xAI: $0.10 an hour (REST).
    ("https://docs.x.ai/developers/pricing",): {"grok-voice-transcribe-2.0": 0.10 / 3600},
    # ElevenLabs: $0.20 an hour for batch Scribe since 2026-11-17 (key terms are an add-on the estimate leaves out).
    ("https://elevenlabs.io/pricing/api",): {"scribe_v3": 0.20 / 3600, "scribe_v2": 0.20 / 3600,
                                            "scribe_v2_medical": 0.20 / 3600},
    # Fish Audio: transcribe-2-pro $0.16 an hour ($0.06 until 2027-01-01 08:00 UTC, a launch price), the others $0.36.
    _FISH_PRICING: {"transcribe-2-pro": 0.16 / 3600, "transcribe-1-pro": 0.36 / 3600, "transcribe-1": 0.36 / 3600},
    # MiniMax: $0.38 an hour.
    _MINIMAX_PRICING: {"asr-1.0": 0.38 / 3600},
    # Gemini Transcribe 1: Google's blended estimate of its token prices, $0.0032 a minute.
    _GEMINI_PRICING: {"gemini-transcribe-1": 0.0032 / 60},
    # Azure fast transcription and LLM Speech: $0.36 an hour (pay-as-you-go, every commercial region).
    ("https://azure.microsoft.com/en-us/pricing/details/speech/",): {"azure-transcribe": 0.36 / 3600,
                                                                    "azure-llm-speech": 0.36 / 3600},
    # Model Studio (International, Singapore; Paraformer is Beijing-only). Qwen-Audio 3.1 is billed by tokens.
    _MODEL_STUDIO_PRICING: {"qwen-audio-3.0-asr-flash": 0.000035, "qwen-audio-3.0-asr-flash-filetrans": 0.000035,
                            "fun-asr": 0.000035, "fun-asr-flash-2026-06-15": 0.000035, "qwen3-asr-flash": 0.000035,
                            "qwen3-asr-flash-filetrans": 0.000035, "paraformer-v2": 0.000012,
                            "paraformer-8k-v2": 0.000012},
    # OpenRouter's per-second listings (each response also reports what it cost, which settles the task).
    ("https://openrouter.ai/api/v1/models?output_modalities=transcription",): {
        "openai/gpt-transcribe": 0.000075, "openai/whisper-1": 0.0001, "x-ai/grok-stt-2.0": 0.10 / 3600,
        "elevenlabs/scribe-v2": 0.22 / 3600, "deepgram/nova-3": 0.0000716667,
        "assemblyai/universal-3-6-pro": 0.0000833333,
        "mistralai/voxtral-mini-transcribe-3-0": 0.0000583333,
    },
}
for _sources, _rates in _TRANSCRIPTION_PRICES.items():
    for _model, _per_second in _rates.items():
        _PRICES[_model] = ModelPrice(per_input_second=round(_per_second, 12), as_of="2026-12-17", source_urls=_sources)


def builtin_prices() -> dict[str, ModelPrice]:
    """The built-in price table (a copy; the catalog merges configured overrides)."""
    return dict(_PRICES)


def estimate_cost(
    price: ModelPrice | None,
    *,
    modality: str,
    limits: ModelLimits,
    duration_seconds: float | None = None,
    output_count: int | None = None,
    longest_side: int | None = None,
    input_characters: int | None = None,
    input_bytes: int | None = None,
    voice_clone: bool = False,
    voice_design: bool = False,
    input_image_count: int = 0,
    output_pixels: int | None = None,
    input_video_seconds: float | None = None,
    input_audio_seconds: float | None = None,
) -> float | None:
    """USD estimate of one task, or ``None`` when the model is unpriced.

    image: input images × ``per_input_image`` + outputs × the pixel tier's (else ``per_image``) price; video:
    seconds × the size tier's rate (the model's minimum duration, else 5 s, when the request leaves it open) plus
    known seconds of input video × the input rate; music: seconds × ``per_second`` (30 s by default); audio:
    characters × ``per_character`` and the text's UTF-8 bytes × ``per_utf8_byte``; transcription: the recording's
    seconds × ``per_input_second``. ``per_request`` is added to generation. Voice cloning and voice design instead
    require their own complete ``per_clone`` / ``per_design`` price.
    """
    if price is None or not price.priced:
        return None
    total = price.per_request or 0.0
    if modality == "transcription":
        # A recording of unknown length is not priced with a made-up one: its estimate is unknown.
        if price.per_input_second is None and price.per_request is None:
            return None
        if price.per_input_second is not None:
            if input_audio_seconds is None:
                return None
            total += price.per_input_second * input_audio_seconds
        return round(total, 6)
    if modality == "audio":
        # A text rate cannot price cloning, and a duration rate cannot price
        # unknown-length speech. Never manufacture a zero estimate for either.
        if voice_clone:
            return round(price.per_clone, 6) if price.per_clone is not None else None
        if voice_design:
            return round(price.per_design, 6) if price.per_design is not None else None
        if price.per_character is None and price.per_utf8_byte is None and price.per_request is None:
            return None
        if price.per_character is not None:
            if input_characters is None:
                return None
            total += price.per_character * input_characters
        if price.per_utf8_byte is not None:
            if input_bytes is None:
                return None
            total += price.per_utf8_byte * input_bytes
        return round(total, 6)
    if modality == "image":
        if price.per_input_image is not None:
            total += price.per_input_image * max(0, input_image_count)
        unit = price.image_price_for(output_pixels)
        if unit is not None:
            total += unit * max(1, output_count or 1)
    elif modality == "video":
        seconds = duration_seconds or limits.min_duration_seconds or DEFAULT_VIDEO_SECONDS
        # What best_effort.py will send: a duration outside the model's range is moved into it
        if limits.max_duration_seconds is not None:
            seconds = min(seconds, limits.max_duration_seconds)
        if limits.min_duration_seconds is not None:
            seconds = max(seconds, limits.min_duration_seconds)
        rate = price.rate_for(longest_side)
        if rate is not None:
            total += rate * seconds * max(1, output_count or 1)
        input_rate = price.input_rate_for(longest_side)
        if input_rate is not None and input_video_seconds:
            total += input_rate * input_video_seconds
    else:
        seconds = duration_seconds or DEFAULT_MUSIC_SECONDS
        if price.per_second is not None:
            total += price.per_second * seconds * max(1, output_count or 1)
    return round(total, 6)


def video_rates(price: ModelPrice | None, longest_side: int | None) -> dict[str, float] | None:
    """The rates a video task of this size is billed at, kept with its routing to price what it reports it made.

    ``None`` for an unpriced model or one without a per-second rate (its estimate stays its cost).
    """
    if price is None or not price.priced:
        return None
    rate = price.rate_for(longest_side)
    if rate is None:
        return None
    rates = {"per_second": rate}
    input_rate = price.input_rate_for(longest_side)
    if input_rate is not None:
        rates["per_input_second"] = input_rate
    if price.per_request is not None:
        rates["per_request"] = price.per_request
    return rates


def transcription_rates(price: ModelPrice | None) -> dict[str, float] | None:
    """The rates a transcription is billed at, kept with its routing to price the seconds it reports it read.

    ``None`` for an unpriced model or one without a per-second rate (its estimate stays its cost).
    """
    if price is None or price.per_input_second is None:
        return None
    rates = {"per_input_second": price.per_input_second}
    if price.per_request is not None:
        rates["per_request"] = price.per_request
    return rates


def cost_from_usage(rates: dict[str, Any] | None, seconds: float | None,
                    input_seconds: float | None) -> float | None:
    """A succeeded task's cost from the seconds it reports: made × output rate + read × input rate.

    A video is priced by the seconds it made (and read); a transcription, whose rates have no output rate, by the
    seconds of recording it read. ``None`` without rates or without those seconds (the estimate then stands).
    """
    if rates and rates.get("per_second") is None and rates.get("per_input_second") is not None:
        if input_seconds is None:
            return None
        return round(float(rates.get("per_request") or 0.0)
                     + float(rates["per_input_second"]) * max(0.0, float(input_seconds)), 6)
    if not rates or seconds is None or rates.get("per_second") is None:
        return None
    total = float(rates.get("per_request") or 0.0) + float(rates["per_second"]) * max(0.0, float(seconds))
    if input_seconds and rates.get("per_input_second") is not None:
        total += float(rates["per_input_second"]) * max(0.0, float(input_seconds))
    return round(total, 6)


__all__ = [
    "COST_RATES_KEY",
    "DEFAULT_MUSIC_SECONDS",
    "DEFAULT_VIDEO_SECONDS",
    "ImageTier",
    "ModelPrice",
    "PriceTier",
    "builtin_prices",
    "cost_from_usage",
    "estimate_cost",
    "transcription_rates",
    "video_rates",
]
