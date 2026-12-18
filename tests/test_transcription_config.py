"""Transcription backends from the environment, and a catalogue entry for every model an adapter serves."""

from __future__ import annotations

import importlib

import pytest

from mm_gateway.config import Settings
from mm_gateway.models.catalog import Catalog
from mm_gateway.models.limits import is_catalogued, limits_for
from mm_gateway.registry import _MODEL_ALIASES, _PROVIDER_CLASSES, Registry


@pytest.fixture
def clean_env(monkeypatch):
    import os

    for name in list(os.environ):
        if name.endswith(("_API_KEY", "_API_KEYS", "_BASE_URL", "_MODEL", "_REGION", "_APP_KEY")) \
                or name.startswith(("DEFAULT_", "SPEECH_", "MM_GATEWAY_CONFIG")):
            monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_a_transcription_key_makes_a_transcription_only_backend(clean_env):
    clean_env.setenv("OPENAI_TRANSCRIPTION_API_KEY", "stt-key")
    clean_env.setenv("OPENAI_TRANSCRIPTION_MODEL", "gpt-transcribe-next")
    clean_env.setenv("DEFAULT_TRANSCRIPTION_PROVIDER", "openai-transcription")
    settings = Settings._from_legacy_env()
    backend = next(b for b in settings.backends if b.name == "openai-transcription")
    assert backend.api_key == "stt-key"
    assert backend.extra == {"transcription_only": True, "transcription_model": "gpt-transcribe-next"}
    assert settings.keys[0].default_transcription_backend == "openai-transcription"
    registry = Registry(Settings(backends=[backend], keys=settings.keys))
    modalities = {model["modality"] for model in registry.list_public_models()}
    assert modalities == {"transcription"}
    assert registry.resolve("gpt-transcribe-next", modality="transcription")[1] == "gpt-transcribe-next"
    assert registry.resolve("gateway-transcription-openai", modality="transcription")[1] == "gpt-transcribe"


@pytest.mark.parametrize("spelling", ["ASR", "STT"])
def test_asr_and_stt_are_synonyms(clean_env, spelling):
    clean_env.setenv(f"XAI_{spelling}_API_KEY", "xai-key")
    clean_env.setenv(f"XAI_{spelling}_BASE_URL", "https://api.x.ai/v1")
    backend = next(b for b in Settings._from_legacy_env().backends if b.name == "xai-transcription")
    assert backend.api_key == "xai-key" and backend.base_url == "https://api.x.ai/v1"


def test_without_a_key_the_settings_reach_the_providers_backends(clean_env):
    clean_env.setenv("ELEVENLABS_API_KEY", "shared")
    clean_env.setenv("ELEVENLABS_TRANSCRIPTION_MODEL", "scribe_v4")
    clean_env.setenv("ELEVENLABS_TRANSCRIPTION_BASE_URL", "https://api.eu.residency.elevenlabs.io")
    backend = next(b for b in Settings._from_legacy_env().backends if b.type == "elevenlabs")
    assert backend.extra["transcription_model"] == "scribe_v4"
    assert backend.extra["transcription_base_url"] == "https://api.eu.residency.elevenlabs.io"


def test_doubao_speech_older_console_keys_and_azure_region(clean_env):
    clean_env.setenv("VOLCENGINE_TRANSCRIPTION_API_KEY", "access-key")
    clean_env.setenv("VOLCENGINE_TRANSCRIPTION_APP_KEY", "app-key")
    clean_env.setenv("AZURE_TRANSCRIPTION_API_KEY", "azure-key")
    clean_env.setenv("AZURE_TRANSCRIPTION_REGION", "westeurope")
    backends = {b.name: b for b in Settings._from_legacy_env().backends}
    assert backends["volcengine-transcription"].extra == {"transcription_only": True, "speech_app_key": "app-key"}
    assert backends["azure-transcription"].extra == {"transcription_only": True, "region": "westeurope"}


def test_every_served_transcription_model_and_alias_is_catalogued():
    catalog = Catalog()
    for provider_type, class_name in _PROVIDER_CLASSES.items():
        cls = getattr(importlib.import_module(f"mm_gateway.providers.{provider_type}"), class_name)
        for model in getattr(cls, "transcription_models", []):
            limits = limits_for(model, "transcription")
            assert limits.modality == "transcription" and limits.source_urls, (provider_type, model)
            assert limits.input_modalities == ("audio",), model
            price = catalog.price_for(model)
            if price is not None and price.per_input_second is not None:
                # Between $0.01 and $2 an hour: a slip of units shows here.
                assert 0.01 / 3600 <= price.per_input_second <= 2 / 3600, (model, price.per_input_second)
    for alias, (_, model) in _MODEL_ALIASES.items():
        if "transcription" in alias:
            assert is_catalogued(model) and limits_for(model, "transcription").modality == "transcription", alias
