"""Provider registry.

A single place where providers are constructed from settings and looked up by
name or by model alias. One ``Provider`` instance is built **per named
backend** (so two Volcengine accounts, say ``volcengine-prod`` and
``volcengine-staging``, are two distinct instances). The registry only
instantiates backends that have valid credentials, so unconfigured backends are
simply absent rather than erroring at request time.

Routing is *hybrid*: a front-end key allows a backend if the backend's tags
intersect the key's ``allow_tags`` OR the backend's name is in the key's
``allow_backends``, and the backend's name is not in the key's ``deny_tags``.
Within the usable set, the choice follows: an explicit ``backend_name`` (from
the request) > an explicit ``tag`` (from the request) > the key's per-modality
default tag/backend > the first usable backend.
"""

from __future__ import annotations

import dataclasses
import importlib
from functools import cached_property
from typing import Any

from mm_gateway.config import BackendConfig, KeyConfig, ProxyConfig, Settings
from mm_gateway.core.base import (
    AudioProvider, ImageProvider, MusicProvider, Provider, TranscriptionProvider, VideoProvider, VoiceDesignProvider,
)
from mm_gateway.core.exceptions import (
    ForbiddenError,
    GatewayError,
    ModelNotFoundError,
    ProviderNotConfiguredError,
    ProviderNotFoundError,
    ValidationError,
)
from mm_gateway.models.catalog import Catalog, parse_overrides
from mm_gateway.observability.logging import get_logger
from mm_gateway.observability.resources import ResourceActivity
from mm_gateway.observability.selection import STORE as SELECTION_STORE
from mm_gateway.schemas.audio import UnifiedVoiceDesignRequest
import mm_gateway.router as router

log = get_logger("registry")

# What a backend can serve: the generation modalities and transcription (speech-to-text).
MODALITIES = ("image", "video", "music", "audio", "transcription")

# provider type -> class name (the provider module is mm_gateway.providers.<type>)
_PROVIDER_CLASSES: dict[str, str] = {
    "openai": "OpenAIProvider",
    "google": "GoogleProvider",
    "vertex": "VertexProvider",
    "xai": "XAIProvider",
    "volcengine": "VolcengineProvider",
    "flux": "FluxProvider",
    "openrouter": "OpenRouterProvider",
    "dashscope": "DashScopeProvider",
    "stability": "StabilityProvider",
    "elevenlabs": "ElevenLabsProvider",
    "azure": "AzureProvider",
    "fish": "FishAudioProvider",
    "minimax": "MiniMaxProvider",
    "udioapi": "UdioApiProvider",
    "mureka": "MurekaProvider",
    "acestep": "AceStepProvider",
    "vidu": "ViduProvider",
}

# Gateway-friendly model aliases -> (backend type, real_model). Lets clients call
# a stable name like "gateway-image-pro" without pinning a backend-specific id.
_MODEL_ALIASES: dict[str, tuple[str, str]] = {
    # Aliases follow each provider's documented successor once a target is shut down
    # (gpt-image-1 on 2026-10-23, Imagen 4 and Veo 2/3 on the Gemini API, Seedream 3.0).
    "gateway-image-pro": ("openai", "gpt-image-2.5-sunburst"),
    "gateway-image-fast": ("openai", "gpt-image-2.5-flare"),
    "gateway-image-flux": ("flux", "flux-2-pro-text-to-image"),
    "gateway-image-imagen": ("google", "gemini-nano-banana-2.1"),
    # Vertex AI serves the same Gemini/Veo ids as the AI Studio surface; distinct
    # aliases let a client target the Enterprise platform host explicitly.
    "gateway-image-vertex": ("vertex", "gemini-nano-banana-2.1"),
    "gateway-image-grok": ("xai", "grok-imagine-image"),
    "gateway-image-seedream": ("volcengine", "doubao-seedream-5-0-pro-260628"),
    "gateway-image-wanx": ("dashscope", "wanx2.1-t2i-turbo"),
    "gateway-image-sd": ("stability", "stable-image-core"),
    "gateway-video-pro": ("volcengine", "doubao-seedance-2-0-260128"),
    "gateway-video-veo": ("google", "gemini-omni-1.1-flash"),
    "gateway-video-vertex": ("vertex", "veo-3.1-generate-001"),
    "gateway-video-sora": ("openai", "sora-2"),
    "gateway-video-grok": ("xai", "grok-imagine-video"),
    "gateway-video-wan": ("dashscope", "wanx2.1-t2v-turbo"),
    "gateway-video-svd": ("stability", "stable-video-diffusion"),
    # MiniMax H3 — one omni model; the content parts pick t2v / i2v / r2v.
    "gateway-video-minimax": ("minimax", "MiniMax-H3"),
    # Seedance 2.0 is a single Ark model; the content parts pick t2v / i2v, so
    # both aliases resolve to the same omni model id.
    "gateway-video-seedance-2": ("volcengine", "doubao-seedance-2-0-260128"),
    "gateway-video-seedance-2-i2v": ("volcengine", "doubao-seedance-2-0-260128"),
    # Vidu: viduq3-turbo is the Q3 model that serves every mode (text, first frame, first+last frame, references);
    # viduq2 makes images from text, edits and references.
    "gateway-video-vidu": ("vidu", "viduq3-turbo"),
    "gateway-image-vidu": ("vidu", "viduq2"),
    # Music aliases (Gemini Lyria 3 is the front-end shape; each backend serves a
    # stable id under a friendlier name).
    "gateway-audio-pro": ("openai", "gpt-4o-mini-tts"),
    "gateway-audio-fast": ("elevenlabs", "eleven_flash_v2_5"),
    "gateway-audio-minimax": ("minimax", "speech-2.8-hd"),
    "gateway-audio-azure": ("azure", "azure-tts"),
    "gateway-audio-gemini": ("google", "gemini-3.8-flash-tts"),
    "gateway-audio-qwen": ("dashscope", "qwen-audio-3.1-tts-flash"),
    "gateway-audio-fish": ("fish", "s3-pro"),
    # Transcription: -pro is a model that takes every control (timestamps, speakers, key terms; up to 15 hours).
    "gateway-transcription-pro": ("elevenlabs", "scribe_v3"),
    "gateway-transcription-openai": ("openai", "gpt-transcribe"),
    "gateway-transcription-elevenlabs": ("elevenlabs", "scribe_v3"),
    "gateway-transcription-gemini": ("google", "gemini-transcribe-1"),
    "gateway-transcription-vertex": ("vertex", "gemini-3.5-flash-lite"),
    "gateway-transcription-azure": ("azure", "azure-transcribe"),
    "gateway-transcription-xai": ("xai", "grok-voice-transcribe-2.0"),
    "gateway-transcription-fish": ("fish", "transcribe-2-pro"),
    "gateway-transcription-minimax": ("minimax", "asr-1.0"),
    "gateway-transcription-qwen": ("dashscope", "qwen-audio-3.1-asr-flash-filetrans"),
    "gateway-transcription-doubao": ("volcengine", "volc.seedasr.auc"),
    "gateway-music-lyria": ("google", "lyria-3.5"),
    "gateway-music-vertex": ("vertex", "lyria-3-pro-preview"),
    "gateway-music-elevenlabs": ("elevenlabs", "music_v2"),
    "gateway-music-minimax": ("minimax", "music-3.0"),
    "gateway-music-udio": ("udioapi", "chirp-v6"),
    "gateway-music-mureka": ("mureka", "mureka-9.5"),
    "gateway-music-acestep": ("acestep", "ace-step-1.5"),
}


class Registry:
    def __init__(self, settings: Settings, *, provider_factories: dict | None = None,
                 prepared_backends: dict | None = None):
        self.settings = settings
        self.provider_factories = provider_factories or {}
        self.prepared_backends = prepared_backends or {}
        # backend name -> Provider instance (the *default* account's instance;
        # kept for backward compatibility with ``providers``/``backends``).
        self._backends: dict[str, Provider] = {}
        # backend name -> BackendConfig
        self._configs: dict[str, BackendConfig] = {}
        # (backend name, account id) -> Provider instance (one per credential).
        self._accounts: dict[tuple[str, str], Provider] = {}
        # backend name -> ordered account ids (at least one: "default").
        self._backend_accounts: dict[str, list[str]] = {}
        self._aliases = dict(_MODEL_ALIASES)
        self._alias_backends: dict[str, str] = {}
        # proxy domain -> ProxyConfig (the configured, pass-through proxies).
        self._proxies: dict[str, ProxyConfig] = {}
        # Limits, lifecycle and prices, with the operator's catalog overrides
        # (docs/design/auto-mode.md). Shared by routing, estimates and listings.
        self._catalog = Catalog(parse_overrides(settings.catalog_models))
        self._build()
        self._build_aliases()

    @cached_property
    def activity(self) -> ResourceActivity:
        return ResourceActivity(self.settings.enable_metrics)

    @property
    def catalog(self) -> Catalog:
        # Lazily built for registries assembled without __init__ (test doubles).
        cat = self.__dict__.get("_catalog")
        if cat is None:
            cat = Catalog(parse_overrides(getattr(self.settings, "catalog_models", {}) or {}))
            self.__dict__["_catalog"] = cat
        return cat

    @catalog.setter
    def catalog(self, value: Catalog) -> None:
        self.__dict__["_catalog"] = value

    def _build(self) -> None:
        for cfg in self.settings.backends:
            if not cfg.enabled or (not cfg.configured and cfg.type not in self.provider_factories):
                continue
            cls = self.provider_factories.get(cfg.type)
            cls_name = _PROVIDER_CLASSES.get(cfg.type)
            if cls is None and cls_name is None:
                log.warning("unknown_backend_type", backend=cfg.name, type=cfg.type)
                continue
            if cls is None:
                module = importlib.import_module(f"mm_gateway.providers.{cfg.type}")
                cls = getattr(module, cls_name)
            accounts = cfg.accounts()
            account_ids: list[str] = []
            for account_id, api_key, base_url, extra in accounts:
                per_cfg = self._per_account_config(cfg, account_id, api_key,
                                                   base_url, extra)
                per_cfg = self.prepared_backends.get((cfg.name, account_id), per_cfg)
                try:
                    provider = cls(per_cfg)
                    if provider.supports_audio:
                        provider.voice_presets()
                except ProviderNotConfiguredError as exc:
                    log.info("backend_account_skipped", backend=cfg.name,
                             account=account_id, reason=exc.message)
                    continue
                except Exception as exc:  # noqa: BLE001
                    log.error("backend_account_init_failed", backend=cfg.name,
                              account=account_id, error=str(exc))
                    continue
                self._apply_pinned_models(provider, per_cfg)
                self._accounts[(cfg.name, account_id)] = provider
                account_ids.append(account_id)
            if not account_ids:
                # Every account failed to construct → the backend is unusable.
                log.info("backend_skipped", backend=cfg.name, reason="no account built")
                continue
            self._configs[cfg.name] = cfg
            self._backend_accounts[cfg.name] = account_ids
            # The default account (first one) backs the legacy single-instance
            # accessors and explicit (non-auto) resolution.
            default = self._accounts[(cfg.name, account_ids[0])]
            self._backends[cfg.name] = default
            log.info("backend_registered", backend=cfg.name, type=cfg.type,
                     tags=cfg.tags, accounts=account_ids, image=default.supports_image,
                     video=default.supports_video, music=default.supports_music,
                     audio=default.supports_audio,
                     transcription=getattr(default, "supports_transcription", False))

        # General pass-through proxies. Unlike provider backends they carry no
        # SDK instance — the proxy runner forwards raw HTTP/WebSocket — so only
        # the configured ProxyConfig is retained, keyed by upstream domain (the
        # proxy's routing identity) for the routes.
        for proxy in self.settings.proxies:
            if not proxy.enabled or not proxy.configured:
                continue
            proxy = self._resolve_proxy(proxy)
            if proxy.host in self._proxies or proxy.host in self._backends:
                log.warning("proxy_domain_collision", domain=proxy.host)
                continue
            self._proxies[proxy.host] = proxy
            log.info("proxy_registered", proxy=proxy.host,
                     base_url=proxy.base_url, tags=proxy.tags,
                     accounts=[aid for aid, _ in proxy.enumerate_accounts()])

    def _per_account_config(self, cfg: BackendConfig, account_id: str,
                            api_key: str | None, base_url: str | None,
                            extra: dict[str, Any]) -> BackendConfig:
        """Build a per-account BackendConfig so the provider sees the right creds.

        A provider constructor reads ``backend.api_key`` / ``backend.base_url`` /
        ``backend.extra``; for a multi-account backend each account carries its
        own key (and optional base_url). The account id is stashed on ``extra``
        so adapters/selection can attribute outcomes to the right account.
        """
        merged = dict(extra)
        merged.setdefault("__account_id", account_id)
        # Resolve the effective outbound proxy onto ``extra``: a backend- or
        # account-level override (already in ``extra["outbound_proxy"]``) wins
        # over the global ``settings.outbound_proxy``; when neither is set the
        # key is simply absent and the provider builds a direct (env-honoring)
        # client. The provider init thus reads one authoritative URL from
        # ``backend.extra["outbound_proxy"]`` with no settings access of its own.
        merged.setdefault("outbound_proxy", self.settings.outbound_proxy)
        return BackendConfig(
            name=cfg.name, type=cfg.type, api_key=api_key or cfg.api_key,
            base_url=base_url or cfg.base_url, tags=list(cfg.tags), extra=merged,
            models=cfg.models, model_aliases=cfg.model_aliases,
        )

    def _resolve_proxy(self, proxy: ProxyConfig) -> ProxyConfig:
        """Bake the effective outbound-proxy URL onto a :class:`ProxyConfig`.

        A per-proxy ``outbound_proxy`` override wins over the global
        :attr:`Settings.outbound_proxy`; when neither is set the field stays
        ``None`` and the proxy runner builds a direct (env-honoring) httpx client
        / websockets connection. The proxy runner and ``bridge_websocket`` read
        one authoritative URL off ``proxy.outbound_proxy`` with no settings
        access of their own — mirroring how backend overrides land on
        ``extra["outbound_proxy"]``.
        """
        effective = proxy.outbound_proxy or self.settings.outbound_proxy
        if proxy.outbound_proxy == effective:
            return proxy
        return dataclasses.replace(proxy, outbound_proxy=effective)

    def _apply_pinned_models(self, provider: Provider, cfg: BackendConfig) -> None:
        if cfg.extra.get("audio_only") or cfg.extra.get("transcription_only"):
            provider.image_models = []
            provider.video_models = []
            provider.music_models = []
        if cfg.extra.get("transcription_only"):
            provider.audio_models = []
        # Honor an operator-pinned image model (BackendConfig.extra[
        # "image_model"], set by the legacy env-var layout's *_MODEL). Append it
        # to this instance's served list so resolve() and /v1/models accept it
        # even if it isn't in the provider's hardcoded catalogue (e.g. a freshly
        # released model id). The instance attribute shadows the ClassVar, so
        # other backends of the same type are unaffected.
        extra_model = cfg.extra.get("image_model")
        if extra_model and provider.supports_image and extra_model not in provider.image_models:
            provider.image_models = [*provider.image_models, extra_model]
        extra_video = cfg.extra.get("video_model")
        if extra_video and provider.supports_video and extra_video not in provider.video_models:
            provider.video_models = [*provider.video_models, extra_video]
        extra_audio = cfg.extra.get("audio_model")
        if extra_audio and provider.supports_audio and extra_audio not in provider.audio_models:
            provider.audio_models = [*provider.audio_models, extra_audio]
        extra_music = cfg.extra.get("music_model")
        if extra_music and provider.supports_music and extra_music not in provider.music_models:
            provider.music_models = [*provider.music_models, extra_music]
        extra_transcription = cfg.extra.get("transcription_model")
        if extra_transcription and getattr(provider, "supports_transcription", False) \
                and extra_transcription not in provider.transcription_models:
            provider.transcription_models = [*provider.transcription_models, extra_transcription]
        if cfg.models is not None:
            if cfg.models.get("voice_design") and not (provider.supports_audio and isinstance(provider, VoiceDesignProvider)):
                raise GatewayError(f"Backend '{cfg.name}' does not support voice design models.",
                                   code="invalid_config", status_code=422)
            for modality in MODALITIES:
                models = list(cfg.models.get(modality, []))
                if models and not self._serves_modality(provider, modality):
                    raise GatewayError(f"Backend '{cfg.name}' does not support {modality} models.",
                                       code="invalid_config", status_code=422)
                setattr(provider, f"{modality}_models", models)
        if isinstance(provider, VoiceDesignProvider):
            self.catalog.register_voice_design_models(provider.active_voice_design_models)

    def _build_aliases(self) -> None:
        """Keep custom aliases tied to their named backend, including disabled ones."""
        self._aliases = dict(_MODEL_ALIASES)
        self._alias_backends = {}
        custom_aliases = {alias for cfg in self.settings.backends for alias in cfg.model_aliases}
        raw_ids = {model for cfg in self.settings.backends for models in (cfg.models or {}).values() for model in models}
        if raw_ids.intersection(self._aliases):
            raise GatewayError("Active model IDs must name upstream models, not built-in gateway aliases.",
                               code="invalid_config", status_code=422)
        raw_ids.update(model for provider in self._backends.values()
                       for modality in MODALITIES
                       for model in self._modality_models(provider, modality, include_designs=True))
        for cfg in self.settings.backends:
            for alias, target in cfg.model_aliases.items():
                if alias in self._aliases or alias in raw_ids:
                    raise GatewayError(f"Model alias '{alias}' conflicts with an existing model or alias.",
                                       code="invalid_config", status_code=422)
                if target in _MODEL_ALIASES or target in custom_aliases:
                    raise GatewayError("Model aliases must point to upstream models, not other aliases.",
                                       code="invalid_config", status_code=422)
                provider = self._backends.get(cfg.name)
                if provider and not any(target in self._modality_models(provider, modality)
                                        for modality in MODALITIES):
                    raise GatewayError(f"Alias '{alias}' must target an active model on backend '{cfg.name}'.",
                                       code="invalid_config", status_code=422)
                self._aliases[alias] = (cfg.type, target)
                self._alias_backends[alias] = cfg.name

    @property
    def providers(self) -> dict[str, Provider]:
        """Backwards-compatible alias keyed by backend name."""
        return dict(self._backends)

    @property
    def backends(self) -> dict[str, Provider]:
        return dict(self._backends)

    def backend_names(self) -> list[str]:
        return list(self._backends)

    def usable_backends(self, key: KeyConfig) -> list[str]:
        """Backend names the key may use, per the hybrid allow/deny rule."""
        allowed: list[str] = []
        for name in self._backends:
            cfg = self._configs[name]
            if name in key.deny_tags or cfg.type in key.deny_tags:
                continue
            tag_ok = bool(set(cfg.tags) & set(key.allow_tags))
            name_ok = name in key.allow_backends
            # An open key (no allow_tags/allow_backends) may use every backend.
            open_key = not key.allow_tags and not key.allow_backends
            if tag_ok or name_ok or open_key:
                allowed.append(name)
        return allowed

    def proxy_names(self) -> list[str]:
        """Proxy domains (the routing identity), for diagnostics/listing."""
        return list(self._proxies)

    def proxy(self, domain: str) -> ProxyConfig:
        """Return the configured :class:`ProxyConfig` for ``domain``.

        ``domain`` is the upstream host (the proxy's routing identity, matched
        case-insensitively against the request's ``/proxy/{domain}/...`` path
        segment). Raises ``ProviderNotFoundError`` (404) when no such proxy is
        configured; ``ForbiddenError`` (403) when it exists but the
        authenticated key is not allowed to use it — both surface so a caller
        can tell a typo from a permissions gap.
        """
        proxy = self._proxies.get(domain)
        if proxy is None:
            raise ProviderNotFoundError(f"Proxy '{domain}' is not configured.")
        return proxy

    def usable_proxies(self, key: KeyConfig | None) -> list[str]:
        """Proxy domains a key may use, via the same hybrid allow/deny rule.

        A key is authorised for a proxy by the proxy's domain in
        ``allow_backends``, by ``tags`` intersection, or as an open key (no
        allow_tags/allow_backends). Domains the key denies (in ``deny_tags``)
        are excluded.
        """
        if key is None:
            return list(self._proxies)
        allowed: list[str] = []
        for domain, proxy in self._proxies.items():
            if domain in key.deny_tags:
                continue
            tag_ok = bool(set(proxy.tags) & set(key.allow_tags))
            domain_ok = domain in key.allow_backends
            open_key = not key.allow_tags and not key.allow_backends
            if tag_ok or domain_ok or open_key:
                allowed.append(domain)
        return allowed

    def _modality_models(self, prov: Provider, modality: str, *, include_designs: bool = False) -> list[str]:
        if modality == "transcription":
            # Providers made before transcription existed (a plugin's, say) have no such list.
            return getattr(prov, "transcription_models", [])
        if modality == "audio":
            # Clients discover design IDs as audio. Only design requests may route to them.
            if include_designs and isinstance(prov, VoiceDesignProvider):
                return list(dict.fromkeys([*prov.audio_models, *prov.active_voice_design_models]))
            return prov.audio_models
        if modality == "image":
            return prov.image_models
        if modality == "music":
            return prov.music_models
        return prov.video_models

    def list_models(self, key: KeyConfig | None = None) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        usable = self.usable_backends(key) if key else list(self._backends)
        for alias, (btype, real) in self._aliases.items():
            custom_backend = getattr(self, "_alias_backends", {}).get(alias)
            modalities = MODALITIES if custom_backend else (
                next((m for m in ("transcription", "video", "music", "audio") if m in alias), "image"),)
            for modality in modalities:
                if any(self._configs[name].type == btype
                       and (not custom_backend or name == custom_backend)
                       and self._serves_modality(self._backends[name], modality)
                       and (real in self._modality_models(self._backends[name], modality)
                            or (not custom_backend and self._configs[name].models is None))
                       for name in usable if name in self._configs):
                    models.append({"id": alias, "type": btype, "underlying": real, "modality": modality})
        for name in usable:
            prov = self._backends[name]
            for m in prov.image_models:
                models.append({"id": m, "provider": name, "modality": "image"})
            for m in prov.video_models:
                models.append({"id": m, "provider": name, "modality": "video"})
            for m in self._modality_models(prov, "audio", include_designs=True):
                models.append({"id": m, "provider": name, "modality": "audio"})
            for m in prov.music_models:
                models.append({"id": m, "provider": name, "modality": "music"})
            if getattr(prov, "supports_transcription", False):
                for m in getattr(prov, "transcription_models", []):
                    models.append({"id": m, "provider": name, "modality": "transcription"})
        return models

    def list_public_models(self, key: KeyConfig | None = None) -> list[dict[str, str]]:
        """Return the provider-neutral model catalogue exposed to clients."""
        public: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for model in self.list_models(key):
            identity = (model["id"], model["modality"])
            if identity in seen:
                continue
            seen.add(identity)
            # Retired models cannot serve requests; /v1/models/limits still
            # lists them (with lifecycle) so clients can migrate pinned ids.
            if self.model_lifecycle(model["id"], model["modality"]) == "retired":
                continue
            public.append({
                "id": model["id"],
                "object": "model",
                "modality": model["modality"],
            })
        return public

    def list_model_limits(self, key: KeyConfig | None = None) -> list[dict[str, Any]]:
        """Return the catalogue with each model's documented input/output limits.

        Each entry is the public model object plus a ``limits`` member holding
        the neutral limits (input modalities, max prompt length, max output
        count, supported sizes/durations, per-role support flags, ...). An
        alias resolves to its underlying model's limits so a client crafting a
        prompt for ``gateway-image-pro`` sees ``gpt-image-1``'s real limits.
        Models with no documented entry get a permissive ``limits`` object.
        """
        entries: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for model in self.list_models(key):
            identity = (model["id"], model["modality"])
            if identity in seen:
                continue
            seen.add(identity)
            modality = model["modality"]
            # An alias pins a backend *type*; its limits are the underlying
            # model's. A raw underlying id is looked up directly.
            underlying = model["id"]
            if underlying in self._aliases:
                _btype, underlying = self._aliases[underlying]
            limits = self.catalog.public_limits(underlying, modality)
            entries.append({
                "id": model["id"],
                "object": "model",
                "modality": modality,
                "limits": limits,
            })
        return entries

    # Model id values that mean "the gateway should pick a backend+model for me".
    # A request that omits ``model`` (None) or sets it to ``auto`` triggers
    # auto-routing via :mod:`mm_gateway.router` + the limits catalogue.
    AUTO_MODEL: frozenset[str] = frozenset({"", "auto"})

    def resolve(
        self,
        model: str | None,
        key: KeyConfig | None = None,
        *,
        modality: str = "image",
        tag: str | None = None,
        backend_name: str | None = None,
        request: Any = None,
    ) -> tuple[Provider, str, str]:
        """Return ``(provider, real_model, backend_name)`` for a request.

        ``key`` scopes which backends are usable (raises ``ForbiddenError`` if
        none). Within the usable set, ``backend_name`` > ``tag`` > the key's
        per-modality defaults > first usable backend that serves the model.

        When ``model`` is ``None`` or ``"auto"`` (auto-routing), ``request``
        must carry the unified request so the router can score each candidate
        model's limits against the request's input profile. The explicit
        ``backend_name``/``tag`` overrides still apply as preferences.
        """
        if model is None or model.lower() in self.AUTO_MODEL:
            if request is None:
                raise ValidationError(
                    "Auto-routing requires the request payload; pass the unified "
                    "request to resolve()."
                )
            return self.resolve_auto(request, key, modality=modality, tag=tag,
                                    backend_name=backend_name)

        usable = self.usable_backends(key) if key else list(self._backends)
        if key and not usable:
            raise ForbiddenError(f"API key '{key.id}' is not allowed to use any backend.")

        real_model, candidates = self.backends_serving(
            model, key, modality=modality, backend_name=backend_name,
            include_designs=isinstance(request, UnifiedVoiceDesignRequest))

        chosen: str | None = None
        if backend_name and backend_name in candidates:
            chosen = backend_name
        elif tag:
            tagged = [n for n in candidates if tag in self._configs[n].tags]
            if not tagged:
                raise ValidationError(
                    f"Routing profile '{tag}' is unavailable for model '{model}'."
                )
            chosen = tagged[0]
        if chosen is None and key:
            if modality == "image":
                default = key.default_image_backend
                default_tag = key.default_image_tag
            elif modality == "transcription":
                default = key.default_transcription_backend
                default_tag = key.default_transcription_tag
            elif modality == "audio":
                default = key.default_audio_backend
                default_tag = key.default_audio_tag
            elif modality == "music":
                default = key.default_music_backend
                default_tag = key.default_music_tag
            else:
                default = key.default_video_backend
                default_tag = key.default_video_tag
            if default and default in candidates:
                chosen = default
            elif default_tag:
                tagged = [n for n in candidates if default_tag in self._configs[n].tags]
                if tagged:
                    chosen = tagged[0]
        if chosen is None:
            chosen = candidates[0]

        return self._backends[chosen], real_model, chosen

    def resolve_auto(
        self,
        request: Any,
        key: KeyConfig | None = None,
        *,
        modality: str = "image",
        tag: str | None = None,
        backend_name: str | None = None,
    ) -> tuple[Provider, str, str]:
        """Pick a backend+model whose documented limits fit the request.

        Enumerates every model the usable backends serve for ``modality``,
        scores each against the request's input profile (modality, roles,
        prompt length, output count, dimensions/duration/fps) using the limits
        catalogue, and prefers — among the fitting candidates — the key's
        per-modality default backend, then its default tag, then the candidate
        that satisfies the most optional controls, then a stable config order.
        Raises ``ModelNotFoundError`` when no configured model can serve the
        request (every candidate failed a hard limit or modality check).
        """
        usable = self.usable_backends(key) if key else list(self._backends)
        if key and not usable:
            raise ForbiddenError(f"API key '{key.id}' is not allowed to use any backend.")
        # An explicit backend pin scopes auto-routing to that backend only.
        if backend_name and backend_name in usable:
            usable = [backend_name]

        profile = router.profile_for(request)
        default_backend = self._key_default_backend(key, modality)
        default_tag = self._key_default_tag(key, modality)

        # (sort_key, name, model). The sort key encodes the preference order:
        # key default backend > key default tag > most optional controls > the
        # stable backend/model index. (All ascending except optional_hits.)
        scored: list[tuple[tuple[int, int, int, int, int], str, str]] = []
        for b_index, name in enumerate(usable):
            prov = self._backends[name]
            if not self._serves_modality(prov, modality):
                continue
            cfg_tags = self._configs[name].tags if name in self._configs else []
            # A routing-profile tag override scopes candidates to tagged backends.
            if tag and tag not in cfg_tags:
                continue
            default_backend_rank = 0 if name == default_backend else 1
            default_tag_rank = 0 if (default_tag and default_tag in cfg_tags) else 1
            models = self._modality_models(prov, modality, include_designs=profile.wants_voice_design)
            for m_index, model in enumerate(models):
                limits = self.catalog.limits_for(model, modality)
                if limits.lifecycle(self.catalog.today()) == "retired":
                    continue
                s = router.score(profile, limits, backend_index=b_index,
                                 model_index=m_index)
                if not s.fits:
                    continue
                sort_key = (default_backend_rank, default_tag_rank,
                            -s.optional_hits, b_index, m_index)
                scored.append((sort_key, name, model))

        if not scored:
            # Auto-route failure is a 422 validation error (the request's input
            # is incompatible with every configured model), not a 404: no
            # specific model id was requested. The explicit-model "no backend
            # serves this id" path above keeps raising ModelNotFoundError (404).
            raise GatewayError(
                "No configured model can serve this auto-routed request; relax "
                "the input (fewer images, smaller dimensions, shorter duration) "
                "or set an explicit model.",
                code="validation_error",
                status_code=422,
            )
        scored.sort(key=lambda item: item[0])
        candidates = self._rank_auto_candidates(scored, modality)
        if not candidates:
            # Auto-route failure is a 422 validation error (the request's input
            # is incompatible with every configured model), not a 404: no
            # specific model id was requested. The explicit-model "no backend
            # serves this id" path above keeps raising ModelNotFoundError (404).
            raise GatewayError(
                "No configured model can serve this auto-routed request; relax "
                "the input (fewer images, smaller dimensions, shorter duration) "
                "or set an explicit model.",
                code="validation_error",
                status_code=422,
            )
        prov, account_id, model, name = candidates[0]
        # Stash the account on the provider instance so the service's
        # outcome-recording (latency / rate-limit) attributes to the right
        # credential. Set defensively — some test fakes may not allow setattr.
        try:
            prov.account_id = account_id  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        return prov, model, name

    def enumerate_auto_candidates(
        self,
        request: Any,
        key: KeyConfig | None = None,
        *,
        modality: str = "image",
        tag: str | None = None,
        backend_name: str | None = None,
    ) -> list[tuple[Provider, str, str, str]]:
        """Return ``(provider, account_id, model, backend_name)`` ranked best-first.

        Same fit/limits logic as :meth:`resolve_auto`, but every fitting candidate
        is returned in health-ranked order rather than just the top one. The
        ranking blends the router's static preference (key defaults > most
        optional controls > stable order) with the selection store's live health
        score (success rate + latency + rate-limit cooldown): a candidate in a
        rate-limit cooldown sinks to the bottom, a healthy fast one rises. Each
        backend's accounts are interleaved so a multi-account backend contributes
        one candidate per credential — the retry layer then tries the next
        account (same backend) or the next backend in turn.

        Used by the services' retry-across-backends loop in auto mode. Raises
        the same 422 :class:`GatewayError` as :meth:`resolve_auto` when nothing
        fits.
        """
        usable = self.usable_backends(key) if key else list(self._backends)
        if key and not usable:
            raise ForbiddenError(f"API key '{key.id}' is not allowed to use any backend.")
        if backend_name and backend_name in usable:
            usable = [backend_name]

        profile = router.profile_for(request)
        default_backend = self._key_default_backend(key, modality)
        default_tag = self._key_default_tag(key, modality)

        scored: list[tuple[tuple[int, int, int, int, int], str, str]] = []
        for b_index, name in enumerate(usable):
            prov = self._backends[name]
            if not self._serves_modality(prov, modality):
                continue
            cfg_tags = self._configs[name].tags if name in self._configs else []
            if tag and tag not in cfg_tags:
                continue
            default_backend_rank = 0 if name == default_backend else 1
            default_tag_rank = 0 if (default_tag and default_tag in cfg_tags) else 1
            models = self._modality_models(prov, modality, include_designs=profile.wants_voice_design)
            for m_index, model in enumerate(models):
                limits = self.catalog.limits_for(model, modality)
                if limits.lifecycle(self.catalog.today()) == "retired":
                    continue
                s = router.score(profile, limits, backend_index=b_index,
                                 model_index=m_index)
                if not s.fits:
                    continue
                sort_key = (default_backend_rank, default_tag_rank,
                            -s.optional_hits, b_index, m_index)
                scored.append((sort_key, name, model))
        scored.sort(key=lambda item: item[0])
        return self._rank_auto_candidates(scored, modality)

    def _rank_auto_candidates(
        self, scored: list[tuple[tuple, str, str]], modality: str,
    ) -> list[tuple[Provider, str, str, str]]:
        """Expand a static-ranked list into per-account, health-ranked candidates.

        ``scored`` is the router's static ordering (key defaults → optional
        hits → stable index). For each ``(backend, model)`` entry we emit one
        candidate per account (credential) the backend carries, attribute it a
        live health score from the selection store, and reorder so healthy,
        fast, non-rate-limited candidates come first while keeping the static
        preference as a tie-breaker. A candidate in a rate-limit cooldown sinks
        to the very bottom (the retry layer still tries it last rather than
        dropping it, in case the cooldown is stale). Returns ``[]`` when no
        candidate fits.
        """
        if not scored:
            return []
        expanded: list[tuple[tuple, Provider, str, str, str]] = []
        for rank, name, model in scored:
            account_ids = self._backend_accounts.get(name, ["default"])
            for account_id in account_ids:
                prov = self._accounts.get((name, account_id)) or self._backends.get(name)
                if prov is None:
                    continue
                health = SELECTION_STORE.score(backend=name, account=account_id,
                                               model=model, modality=modality)
                rate_limited = SELECTION_STORE.is_rate_limited(
                    backend=name, account=account_id, model=model, modality=modality,
                )
                # Sort key: (rate_limited_flag desc→so healthy first, then
                # health desc, then the static rank asc). ``rate_limited`` is
                # 0/1 so healthy (0) sorts before rate-limited (1).
                health_key = (1 if rate_limited else 0, -health, rank, name, account_id)
                expanded.append((health_key, prov, account_id, model, name))
        expanded.sort(key=lambda item: (item[0][0], item[0][1], item[0][2]))
        return [(p, aid, m, n) for (_, p, aid, m, n) in expanded]

    # -- auto-mode planner helpers (mm_gateway.auto_mode) ------------------- #

    def model_lifecycle(self, model: str, modality: str) -> str:
        """Lifecycle of a public model id (aliases resolve to their underlying model)."""
        underlying = self._aliases[model][1] if model in self._aliases else model
        return self.catalog.lifecycle(underlying, modality)

    def resolve_model_id(self, model: str, usable: list[str]) -> tuple[str | None, str]:
        """``(alias backend type or None, real model id)`` for a pinned model id."""
        if model in self._aliases:
            return self._aliases[model]
        # A slash may be part of a native upstream id (e.g. OpenRouter).
        # An explicitly advertised id takes precedence over legacy type/id syntax.
        if any(model in self._modality_models(self._backends[name], modality, include_designs=True)
               for name in usable for modality in MODALITIES):
            return None, model
        if "/" in model:
            prefix, rest = model.split("/", 1)
            if prefix in (self._configs[n].type for n in usable if n in self._configs):
                return prefix, rest
        return None, model

    def backends_serving(self, model: str, key: KeyConfig | None, *, modality: str,
                         backend_name: str | None = None, include_designs: bool = False) -> tuple[str, list[str]]:
        """``(real model, usable backends serving it)`` in :meth:`resolve`'s preference order.

        Same ``serves`` rule as :meth:`resolve` (explicit backend pin, modality
        support, known model / alias type / dynamic catalogue), ordered by the
        explicit backend, the key's per-modality default backend and tag, then
        the configuration order. Raises like :meth:`resolve` when the key may
        use no backend or none serves the model.
        """
        usable = self.usable_backends(key) if key else list(self._backends)
        if key and not usable:
            raise ForbiddenError(f"API key '{key.id}' is not allowed to use any backend.")
        alias_type, real_model = self.resolve_model_id(model, usable)
        alias_backend = getattr(self, "_alias_backends", {}).get(model)

        def serves(name: str) -> bool:
            prov = self._backends[name]
            if alias_backend and name != alias_backend:
                return False
            if alias_type and self._configs[name].type != alias_type:
                return False
            known = self._modality_models(prov, modality, include_designs=include_designs)
            # Explicit allowlists are authoritative, even for aliases, empty
            # lists, dynamic adapters and explicit backend pins.
            if self._configs[name].models is not None:
                return self._serves_modality(prov, modality) and real_model in known
            if modality == "audio" and isinstance(prov, VoiceDesignProvider) \
                    and real_model in prov.active_voice_design_models and real_model not in known:
                return False
            if backend_name and name == backend_name:
                return True
            if not self._serves_modality(prov, modality):
                return False
            return real_model in known or alias_type == self._configs[name].type or not known

        candidates = [n for n in usable if serves(n)]
        if not candidates:
            raise ModelNotFoundError(f"No backend configured for model '{model}'.")
        default_backend = self._key_default_backend(key, modality)
        default_tag = self._key_default_tag(key, modality)

        def rank(name: str) -> tuple[int, int, int, int]:
            tags = self._configs[name].tags
            return (
                0 if backend_name and name == backend_name else 1,
                0 if name == default_backend else 1,
                0 if default_tag and default_tag in tags else 1,
                candidates.index(name),
            )

        return real_model, sorted(candidates, key=rank)

    def usable_for_modality(self, key: KeyConfig | None, modality: str,
                            backend_name: str | None = None) -> list[str]:
        """Usable backends (config order) that implement ``modality``."""
        usable = self.usable_backends(key) if key else list(self._backends)
        if key and not usable:
            raise ForbiddenError(f"API key '{key.id}' is not allowed to use any backend.")
        if backend_name and backend_name in usable:
            usable = [backend_name]
        return [n for n in usable if self._serves_modality(self._backends[n], modality)]

    def models_of(self, backend: str, modality: str, *, include_designs: bool = False) -> list[str]:
        return list(self._modality_models(self._backends[backend], modality, include_designs=include_designs))

    def tags_of(self, backend: str) -> list[str]:
        cfg = self._configs.get(backend)
        return list(cfg.tags) if cfg else []

    def accounts_of(self, backend: str) -> list[tuple[str, Provider]]:
        """``(account id, provider)`` per credential of ``backend``."""
        out: list[tuple[str, Provider]] = []
        for account_id in self._backend_accounts.get(backend, ["default"]):
            prov = self._accounts.get((backend, account_id)) or self._backends.get(backend)
            if prov is not None:
                out.append((account_id, prov))
        return out

    def key_defaults(self, key: KeyConfig | None, modality: str) -> tuple[str | None, str | None]:
        return self._key_default_backend(key, modality), self._key_default_tag(key, modality)

    # -- helpers ------------------------------------------------------------ #

    def _serves_modality(self, prov: Provider, modality: str) -> bool:
        if modality == "transcription":
            return getattr(prov, "supports_transcription", False)
        if modality == "audio":
            return prov.supports_audio
        if modality == "image":
            return prov.supports_image
        if modality == "video":
            return prov.supports_video
        return prov.supports_music

    def _key_default_backend(self, key: KeyConfig | None, modality: str) -> str | None:
        if not key:
            return None
        if modality == "transcription":
            return key.default_transcription_backend
        if modality == "audio":
            return key.default_audio_backend
        if modality == "image":
            return key.default_image_backend
        if modality == "video":
            return key.default_video_backend
        return key.default_music_backend

    def _key_default_tag(self, key: KeyConfig | None, modality: str) -> str | None:
        if not key:
            return None
        if modality == "transcription":
            return key.default_transcription_tag
        if modality == "audio":
            return key.default_audio_tag
        if modality == "image":
            return key.default_image_tag
        if modality == "video":
            return key.default_video_tag
        return key.default_music_tag

    def get(self, name: str) -> Provider:
        prov = self._backends.get(name)
        if prov is None:
            raise ProviderNotFoundError(f"Backend '{name}' is not available.")
        return prov

    def image_provider(self, name: str) -> ImageProvider:
        prov = self.get(name)
        if not isinstance(prov, ImageProvider):
            raise ProviderNotFoundError(f"Backend '{name}' does not support image generation.")
        return prov  # type: ignore[return-value]

    def video_provider(self, name: str) -> VideoProvider:
        prov = self.get(name)
        if not isinstance(prov, VideoProvider):
            raise ProviderNotFoundError(f"Backend '{name}' does not support video generation.")
        return prov  # type: ignore[return-value]

    def music_provider(self, name: str) -> MusicProvider:
        prov = self.get(name)
        if not isinstance(prov, MusicProvider):
            raise ProviderNotFoundError(f"Backend '{name}' does not support music generation.")
        return prov  # type: ignore[return-value]

    def audio_provider(self, name: str) -> AudioProvider:
        prov = self.get(name)
        if not isinstance(prov, AudioProvider):
            raise ProviderNotFoundError(f"Backend '{name}' does not support audio generation.")
        return prov

    def transcription_provider(self, name: str) -> TranscriptionProvider:
        prov = self.get(name)
        if not isinstance(prov, TranscriptionProvider):
            raise ProviderNotFoundError(f"Backend '{name}' does not support transcription.")
        return prov
