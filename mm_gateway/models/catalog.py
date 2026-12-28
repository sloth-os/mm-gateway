"""The effective model catalogue: built-in limits and prices plus operator overrides.

``catalog.models.<id>`` in the configuration can retire or deprecate a model,
name its replacement, declare native audio, adjust a few routing limits, and
set its price — without waiting for a gateway release
(docs/design/auto-mode.md#configuration). ``same_as`` gives a name (an
aggregator's, say) the limits and price of a built-in entry, the name's own
fields and price on top. The registry owns one ``Catalog``;
the router, the estimate endpoint and the ledger all read through it, so they
agree on every model's limits, lifecycle and price.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from datetime import date
from typing import Any

from mm_gateway.core.exceptions import ConfigError
from mm_gateway.models.limits import Lifecycle, ModelLimits, builtin_limits, is_catalogued, limits_for, utc_today
from mm_gateway.models.pricing import ModelPrice, builtin_prices

# ModelLimits fields an operator may override (routing-relevant, documented values only).
_OVERRIDABLE = {
    "deprecated_on", "retired_on", "replacement", "supports_audio_output",
    "supports_reference_audio", "supports_reference_image", "supports_reference_video",
    "supports_first_frame", "supports_last_frame", "min_duration_seconds",
    "max_duration_seconds", "max_input_images", "min_input_images", "notes", "max_shots", "max_fps",
    "supports_upscale", "supports_frame_interpolation", "supports_segmentation", "supports_performance",
    "supports_video_edit", "supports_video_extension",
    "supports_voice_cloning", "supports_voice_design", "supports_instructions", "max_voice_samples",
    "supports_seed", "supports_language", "supports_preview_text", "max_prompt_chars",
    "min_speed", "max_speed", "exclusive_frames_and_references", "supports_negative_prompt",
    "max_input_bytes", "max_input_duration_seconds", "supports_segment_timestamps", "supports_word_timestamps",
    "supports_diarization", "max_speakers", "supports_prompt", "supports_keyterms", "max_keyterms",
}
_DATES = {"deprecated_on", "retired_on"}


@dataclasses.dataclass(frozen=True)
class ModelOverride:
    modality: str | None
    fields: dict[str, Any]
    price: ModelPrice | None
    same_as: str | None = None


def parse_overrides(raw: dict[str, Any] | None) -> dict[str, ModelOverride]:
    """Validate ``catalog.models`` from the configuration (raises ConfigError)."""
    out: dict[str, ModelOverride] = {}
    for model, spec in (raw or {}).items():
        if not isinstance(spec, dict):
            raise ConfigError(f"catalog.models.{model} must be a mapping")
        spec = dict(spec)
        modality = spec.pop("modality", None)
        if modality is not None and modality not in ("image", "video", "music", "audio", "transcription"):
            raise ConfigError(f"catalog.models.{model}.modality must be image, video, music, audio or transcription")
        same_as = spec.pop("same_as", None)
        if same_as is not None:
            same_as = str(same_as)
            if same_as == str(model) or not is_catalogued(same_as):
                raise ConfigError(
                    f"catalog.models.{model}.same_as must name another model of the built-in catalogue"
                )
        price_raw = spec.pop("price", None)
        unknown = set(spec) - _OVERRIDABLE
        if unknown:
            raise ConfigError(
                f"catalog.models.{model}: unknown field(s) {', '.join(sorted(unknown))}"
            )
        for name in _DATES & set(spec):
            try:
                spec[name] = date.fromisoformat(str(spec[name])).isoformat()
            except ValueError as exc:
                raise ConfigError(f"catalog.models.{model}.{name} must be an ISO date") from exc
        try:
            price = ModelPrice.from_mapping(price_raw) if price_raw is not None else None
        except (ValueError, KeyError, TypeError) as exc:
            raise ConfigError(f"catalog.models.{model}.price: {exc}") from exc
        out[str(model)] = ModelOverride(modality=modality, fields=spec, price=price, same_as=same_as)
    return out


class Catalog:
    """Limits, lifecycle and prices of every model the gateway can route to."""

    def __init__(
        self,
        overrides: dict[str, ModelOverride] | None = None,
        *,
        today: Callable[[], date] = utc_today,
    ) -> None:
        self._overrides = dict(overrides or {})
        self._limits = builtin_limits()
        self._prices = builtin_prices()
        self._voice_design_models: set[str] = set()
        self._today = today

    def register_voice_design_models(self, models: list[str]) -> None:
        """Manual design IDs declare their capability even without a built-in catalogue entry."""
        self._voice_design_models.update(models)

    def today(self) -> date:
        return self._today()

    def _override(self, model: str, modality: str | None = None) -> ModelOverride | None:
        override = self._overrides.get(model)
        if override is None or (modality and override.modality and override.modality != modality):
            return None
        return override

    def limits_for(self, model: str, modality: str) -> ModelLimits:
        """Built-in limits (or the permissive default) with the operator's overrides applied."""
        override = self._override(model, modality)
        base = limits_for(override.same_as if override and override.same_as else model, modality)
        if modality == "audio" and model in self._voice_design_models and base.supports_voice_design is None:
            base = dataclasses.replace(base, supports_voice_design=True, supports_voice_cloning=False)
        if override is None or not override.fields:
            return base
        return dataclasses.replace(base, **override.fields)

    def price_for(self, model: str) -> ModelPrice | None:
        override = self._overrides.get(model)
        if override is not None and override.price is not None:
            return override.price
        if override is not None and override.same_as:
            return self._prices.get(override.same_as)
        return self._prices.get(model)

    def lifecycle(self, model: str, modality: str) -> Lifecycle:
        return self.limits_for(model, modality).lifecycle(self.today())

    def public_limits(self, model: str, modality: str) -> dict[str, Any]:
        """The client-facing limits object, including the model's price when known."""
        out = self.limits_for(model, modality).to_public_dict(self.today())
        price = self.price_for(model)
        if price is not None and price.priced:
            out["price"] = price.to_public_dict()
        return out


__all__ = ["Catalog", "ModelOverride", "parse_overrides"]
