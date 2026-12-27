"""Configuration for mm-gateway.

Configuration is YAML-driven. The canonical source is a ``mm-gateway.yaml``
file (located via the ``MM_GATEWAY_CONFIG`` env var, or ``./mm-gateway.yaml``
by default); environment-variable interpolation (``${ENV}`` and
``${ENV:default}``) lets secrets stay out of the file. For backward
compatibility, if no YAML file is found the settings fall back to a
legacy env-var layout that registers one backend per provider by its
``<NAME>_API_KEY``.

File loads automatically encrypt inline credentials with a private persistent
key, and decrypt them before constructing provider settings.

The model distinguishes **backends** (named, typed provider instances, each
carrying its own credentials and zero or more routing tags) from **keys**
(front-end API keys with allow/deny rules over tags and backends). This lets
the gateway run several instances of the same provider type (e.g. a prod and a
staging Volcengine account) and route a given front-end key to a chosen subset.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mm_gateway.secrets import ENV_PATTERN, SecretStore


def _env(name: str, default: str | None = None) -> str | None:
    val = os.environ.get(name)
    return val if val not in (None, "") else default


def _valid_model_id(value: Any) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= 256 and value.lower() != "auto"
            and not any(c.isspace() for c in value))


def _is_socks_proxy(url: str | None) -> bool:
    """True iff the URL is a SOCKS proxy scheme (``socks4``/``socks4a``/``socks5``/``socks5h``).

    HTTP (``http://``) and HTTPS (``https://``) proxy URLs are handled by the
    transports' built-in CONNECT support; only SOCKS needs the extra
    ``socksio`` / ``python-socks`` / ``aiohttp-socks`` shims, so callers branch
    on this to install the right transport (and surface a clear error if the
    SOCKS shim is missing).
    """
    if not url:
        return False
    return url.lower().split(":", 1)[0] in ("socks4", "socks4a", "socks5", "socks5h")


@dataclass(frozen=True)
class BackendConfig:
    """One named, typed provider instance with credentials and tags.

    ``name`` identifies the instance (it is what a front-end key's
    ``allow_backends``/``default_*_backend`` refers to, and what is recorded on
    task records for poll routing). ``type`` selects the provider adapter
    class (e.g. ``volcengine``, ``openai``). ``tags`` are free-form routing
    labels a key can allow/deny.

    Multiple accounts/keys on one backend: a backend may carry a ``credentials``
    list (each entry a mapping with ``api_key``/``base_url``/``extra``) in
    addition to — or instead of — the single ``api_key``/``base_url``/``extra``
    triple. When ``credentials`` is set the registry builds one provider instance
    per credential and the auto-router/selection layer rotates among them (and
    retries the next account on a rate-limit), so one backend name fronts a
    pool of upstream keys. A backend with no ``credentials`` behaves exactly as
    before — a single (default) account.

    An ``outbound_proxy`` URL may be set on a backend's ``extra`` to route this
    backend's *outbound* traffic (the SDK/httpx client it builds in
    ``__init__``) through an HTTP or SOCKS5 proxy. When unset, the backend
    inherits the global :attr:`Settings.outbound_proxy`. The registry resolves
    the effective URL (backend override wins) onto the per-account config so the
    adapter's ``backend.extra["outbound_proxy"]`` always carries the resolved
    value it should actually use.
    """

    name: str
    type: str
    api_key: str | None = None
    base_url: str | None = None
    tags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    # Per-account credentials. Each entry is a mapping with optional
    # ``api_key``/``base_url``/``extra`` keys; an entry may be a bare string
    # (treated as an ``api_key`` with inherited base_url/extra). When non-empty
    # the single ``api_key``/``base_url``/``extra`` fields are ignored for
    # account enumeration (but still gate ``configured`` below).
    credentials: list[dict[str, Any]] = field(default_factory=list)
    enabled: bool = True
    # None retains the adapter's defaults. An explicit mapping is an allowlist:
    # omitted modalities and empty lists have no active models. The optional
    # voice_design list restricts the upstream IDs used by active speech models.
    models: dict[str, list[str]] | None = None
    model_aliases: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.models is not None:
            if not isinstance(self.models, dict):
                raise ValueError("Backend models must be a modality-to-model-list mapping or null.")
            for modality, models in self.models.items():
                if modality not in {"image", "video", "music", "audio", "voice_design", "transcription"} \
                        or not isinstance(models, list):
                    raise ValueError("Backend models must use image, video, music, audio, voice_design or transcription lists.")
                if any(not _valid_model_id(model) for model in models) or len(models) != len(set(models)):
                    raise ValueError("Active model ids must be unique, nonempty and contain no whitespace.")
        if not isinstance(self.model_aliases, dict):
            raise ValueError("Model aliases must map alias names to target model ids.")
        for alias, target in self.model_aliases.items():
            if not _valid_model_id(alias) or not _valid_model_id(target) or alias.lower() == "auto":
                raise ValueError("Model aliases and targets must be nonempty ids; 'auto' is reserved.")
            if alias == target or target in self.model_aliases:
                raise ValueError("Model aliases must point directly to a model, without alias chains.")
            if self.models is not None and not any(
                target in models for kind, models in self.models.items() if kind != "voice_design"
            ):
                raise ValueError(f"Alias '{alias}' must target an active model.")

    @property
    def configured(self) -> bool:
        # Most backends are usable when they have an API key. Vertex is the
        # exception: it authenticates with a service-account JSON key
        # (credentials_json / credentials_file) or ambient ADC, never an API
        # key — so it is configured once any Vertex signal is present
        # (credentials, project, or an explicit location). Credentials resolve
        # at build time, and location defaults to the global endpoint when
        # unset, so neither is individually required.
        if self.extra.get("auth_plugin"):
            return True
        if self.type == "vertex":
            return any(self.extra.get(k) for k in
                       ("credentials_json", "credentials_file", "project", "location"))
        if self.credentials:
            return any(_cred_api_key(c) for c in self.credentials)
        return bool(self.api_key)

    def accounts(self) -> list[tuple[str, str | None, str | None, dict[str, Any]]]:
        """Enumerate ``(account_id, api_key, base_url, extra)`` per credential.

        ``extra`` is the merged account-over-base dict (account-extra shadows the
        backend-level extra), so a per-account credential can override an
        endpoint or model pin while inheriting the rest. ``base_url`` is the
        account's own override (``None`` means inherit the backend-level one —
        the registry resolves it when building the per-account BackendConfig).
        ``account_id`` is ``id``/``name``/``account`` from the credential entry,
        or a synthetic ``account-<i>`` when omitted. A backend with no
        ``credentials`` yields one ``default`` account built from its single
        api_key/base_url/extra.
        """
        if not self.credentials:
            return [("default", self.api_key, None, dict(self.extra))]
        out: list[tuple[str, str | None, str | None, dict[str, Any]]] = []
        for i, cred in enumerate(self.credentials):
            account_id = _cred_id(cred, i)
            api_key = _cred_api_key(cred)
            base_url = _cred_base_url(cred)
            merged = dict(self.extra)
            cextra = cred.get("extra") if isinstance(cred, dict) else None
            if cextra:
                merged.update(cextra)
            out.append((account_id, api_key, base_url, merged))
        return out


@dataclass(frozen=True)
class ProxyConfig:
    """A general pass-through proxy to an upstream HTTP/WebSocket service.

    Unlike a provider ``BackendConfig`` (which translates a neutral media
    request into a provider SDK call), a proxy forwards the *raw* request
    verbatim — method, path, query string, body, and most client headers — to an
    upstream root URL. A proxy is identified by its upstream **domain** (the
    host of ``base_url``): the public URL is ``/proxy/{domain}/{path}``, and
    the gateway matches the request's domain segment to a configured proxy's
    root — so one proxy per upstream service, no bespoke names to remember.

    The upstream credential is **not** a special field: it lives directly in
    each account's ``headers`` (e.g. ``authorization: Bearer <key>`` or
    ``x-goog-api-key: <key>``). This is a single, provider-agnostic mechanism —
    whatever header line a vendor's API expects is just a header on the
    account, so the proxy supports any provider without per-provider auth
    config. The client's copy of those credential headers is dropped before
    forwarding and the account's value is injected, so the upstream key never
    reaches the client and a caller cannot override it.

    The front-end caller authenticates with the usual bearer key and is
    authorized against the proxy the same hybrid way as backends: by the
    proxy's domain in ``allow_backends``, by ``tags`` intersection, or as an
    open key.

    A proxy fronts a *pool* of upstream accounts: list them under ``accounts``
    (each a mapping with an optional ``id`` and a ``headers`` map). The request
    layer ranks accounts by live health (success rate + latency + rate-limit
    cooldown, the same store as auto-routing) and retries the next account on a
    rate-limit / timeout / upstream 5xx, so one domain fronts a pool of keys.

    HTTP methods, WebSocket upgrades (auto-detected from the client's
    ``Upgrade: websocket`` header — no per-proxy toggle), and event-stream
    (SSE) responses are all transparent: the path, query, and body are
    forwarded unchanged and the upstream response is streamed back.
    """

    base_url: str
    tags: list[str] = field(default_factory=list)
    # Static headers applied to every forwarded request of every account (e.g.
    # a required ``x-goog-user-project``). Per-account ``headers`` shadow
    # these. A header whose interpolated value is ``None`` (an unset
    # ``${ENV:}``) is dropped at enumeration time, so a static header can be
    # left blank in the file without injecting a literal ``"None"`` upstream.
    headers: dict[str, Any] = field(default_factory=dict)
    # Per-account credentials; each entry is a mapping with an optional ``id``
    # and a ``headers`` map carrying that account's credential + overrides.
    accounts: list[dict[str, Any]] = field(default_factory=list)
    # Per-proxy request timeout (seconds). Streaming/SSE responses are not
    # bound by this — only the time to receive the upstream response headers.
    timeout: float = 120.0
    # Route this proxy's *outbound* traffic (the httpx forwarder and the
    # WebSocket bridge) through an HTTP or SOCKS5 proxy. When unset, the proxy
    # inherits the global :attr:`Settings.outbound_proxy`; the registry bakes the
    # effective URL (per-proxy override wins) onto this field at registration so
    # the proxy runner and ``bridge_websocket`` read one authoritative value.
    outbound_proxy: str | None = None
    enabled: bool = True
    auth_plugin: str | None = None

    @property
    def host(self) -> str:
        """The upstream domain — the proxy's routing identity.

        Lowercased so a request's ``/proxy/{domain}/...`` segment matches
        case-insensitively (hostnames are). Falls back to the raw ``base_url``
        if it has no parseable host.
        """
        return (urlparse(self.base_url).hostname or self.base_url).lower()

    @property
    def configured(self) -> bool:
        # An account is usable iff merging its headers over the proxy-level
        # headers yields at least one header (its credential).
        return bool(self.auth_plugin) or any(merged for _, merged in self.enumerate_accounts())

    def enumerate_accounts(self) -> list[tuple[str, dict[str, str]]]:
        """Yield ``(account_id, headers)`` per account.

        ``headers`` is the account's own ``headers`` merged over the
        proxy-level ``headers`` (account wins) — this merged set carries the
        credential and is what the forwarder injects on the upstream request.
        ``account_id`` is ``id``/``name``/``account`` from the entry, or a
        synthetic ``account-<i>``. A header whose value is ``None`` (e.g. an
        unset ``${ENV:}`` in the YAML, which interpolates to empty and parses
        as null) is dropped, so an unset credential leaves the account
        unconfigured rather than injecting a literal ``"None"`` upstream.
        Accounts with no headers (and no inherited proxy-level headers) are
        still yielded — the retry layer surfaces an upstream 401 and moves on
        — but ``configured`` is False when *every* account is empty, so an
        all-empty proxy is not registered at all.
        """
        out: list[tuple[str, dict[str, str]]] = []
        for i, cred in enumerate(self.accounts):
            account_id = _cred_id(cred, i)
            merged = dict(self.headers)
            if isinstance(cred, dict):
                cheaders = cred.get("headers")
                if isinstance(cheaders, dict):
                    merged.update({str(k): str(v) for k, v in cheaders.items() if v is not None})
            out.append((account_id, merged))
        if not out and self.auth_plugin:
            out.append(("default", dict(self.headers)))
        return out


OPTIMIZE_MODES = ("balanced", "cost", "latency")
FALLBACK_MODES = ("none", "same_model", "any")
BUDGET_PERIODS = ("day", "month", "total")


@dataclass(frozen=True)
class KeyBudget:
    """An operator-set spend cap for a key (docs/design/auto-mode.md#budgets-and-the-ledger).

    ``limit_usd`` caps the key's spend per ``period`` (``day``/``month`` are UTC
    calendar periods; ``total`` never resets). ``scopes_limit_usd`` caps every
    client-chosen ``routing.budget.scope`` of the key (lifetime totals).
    """

    limit_usd: float | None = None
    period: str = "month"
    scopes_limit_usd: float | None = None


@dataclass(frozen=True)
class RoutingProfile:
    """A named, server-defined routing policy selected by ``routing.profile``."""

    name: str
    tags: list[str] = field(default_factory=list)
    optimize: str | None = None
    max_cost_usd: float | None = None
    fallback: str | None = None


def _key_budget(raw: Any, key_id: str) -> KeyBudget | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"keys[{key_id}].budget must be a mapping")
    period = str(raw.get("period") or "month")
    if period not in BUDGET_PERIODS:
        raise ValueError(f"keys[{key_id}].budget.period must be one of {', '.join(BUDGET_PERIODS)}")

    def amount(name: str) -> float | None:
        value = raw.get(name)
        if value is None:
            return None
        number = float(value)
        if isinstance(value, bool) or not math.isfinite(number) or number < 0:
            raise ValueError(f"keys[{key_id}].budget.{name} must be finite and non-negative")
        return number

    return KeyBudget(limit_usd=amount("limit_usd"), period=period,
                     scopes_limit_usd=amount("scopes_limit_usd"))


def _routing_profiles(raw: Any) -> dict[str, RoutingProfile]:
    profiles: dict[str, RoutingProfile] = {}
    for name, spec in ((raw or {}).items() if isinstance(raw, dict) else []):
        spec = spec or {}
        if not isinstance(spec, dict):
            raise ValueError(f"routing.profiles.{name} must be a mapping")
        optimize = spec.get("optimize")
        if optimize is not None and optimize not in OPTIMIZE_MODES:
            raise ValueError(f"routing.profiles.{name}.optimize must be one of {', '.join(OPTIMIZE_MODES)}")
        fallback = spec.get("fallback")
        if fallback is not None and fallback not in FALLBACK_MODES:
            raise ValueError(f"routing.profiles.{name}.fallback must be one of {', '.join(FALLBACK_MODES)}")
        max_cost = spec.get("max_cost_usd")
        if max_cost is not None and float(max_cost) <= 0:
            raise ValueError(f"routing.profiles.{name}.max_cost_usd must be positive")
        profiles[str(name)] = RoutingProfile(
            name=str(name),
            tags=[str(t) for t in (spec.get("tags") or [])],
            optimize=optimize,
            max_cost_usd=float(max_cost) if max_cost is not None else None,
            fallback=fallback,
        )
    return profiles


def parse_key_expiry(value: datetime | str | None) -> datetime | None:
    """Accept offset-aware ISO timestamps and YAML timestamps, stored in UTC."""
    if value is None:
        return None
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if isinstance(value, datetime) and value.utcoffset() is not None:
            return value.astimezone(UTC)
    except (ValueError, OverflowError):
        pass
    raise ValueError("expires_at must be an ISO 8601 date and time with Z or a UTC offset")


@dataclass(frozen=True)
class KeyConfig:
    """A front-end API key with routing rules.

    A request authenticated with this key may use any backend whose tags
    intersect ``allow_tags`` OR whose name is in ``allow_backends`` (the hybrid
    usable rule), and never any backend named in ``deny_tags``. Routing then
    picks among the usable backends by an explicit override, the per-modality
    default tag/backend, or the first usable backend.
    """

    id: str
    key: str
    allow_tags: list[str] = field(default_factory=list)
    deny_tags: list[str] = field(default_factory=list)
    allow_backends: list[str] = field(default_factory=list)
    default_image_tag: str | None = None
    default_video_tag: str | None = None
    default_music_tag: str | None = None
    default_audio_tag: str | None = None
    default_transcription_tag: str | None = None
    default_image_backend: str | None = None
    default_video_backend: str | None = None
    default_music_backend: str | None = None
    default_audio_backend: str | None = None
    default_transcription_backend: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # Operator spend cap for this key (None = unlimited).
    budget: KeyBudget | None = None
    enabled: bool = True
    # Independent of the calendar budget. All three apply across modalities.
    total_cost_limit_usd: float | None = None
    total_request_limit: int | None = None
    rate_limit_rpm: int | None = None
    expires_at: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "expires_at", parse_key_expiry(self.expires_at))
        cost = self.total_cost_limit_usd
        if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0):
            raise ValueError(f"keys[{self.id}].total_cost_limit_usd must be finite and non-negative")
        for name, minimum in (("total_request_limit", 0), ("rate_limit_rpm", 1)):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < minimum):
                raise ValueError(f"keys[{self.id}].{name} must be an integer >= {minimum}")

    @property
    def expired(self) -> bool:
        return self.expires_at is not None and datetime.now(UTC) >= self.expires_at


@dataclass(frozen=True)
class Settings:
    host: str = field(default_factory=lambda: _env("HOST", "0.0.0.0") or "0.0.0.0")
    port: int = field(default_factory=lambda: int(_env("PORT", "8000") or "8000"))
    # Public URL prefix stripped by a reverse proxy, e.g. Caddy handle_path.
    root_path: str = field(default_factory=lambda: (_env("ROOT_PATH", "") or "").rstrip("/"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO") or "INFO")
    log_format: str = field(default_factory=lambda: _env("LOG_FORMAT", "json") or "json")
    request_timeout: float = field(default_factory=lambda: float(_env("REQUEST_TIMEOUT", "120") or "120"))
    # When True, video endpoints block until the task completes (sync-style) up to
    # max_sync_wait seconds, then fall back to returning a task id.
    video_sync_default: bool = field(default_factory=lambda: _env("VIDEO_SYNC_DEFAULT", "true").lower() == "true")
    # Same semantics for music endpoints.
    music_sync_default: bool = field(default_factory=lambda: _env("MUSIC_SYNC_DEFAULT", "true").lower() == "true")
    # Same semantics for image endpoints. Most image backends are synchronous
    # (the blocking call runs on the first poll of the synthetic task), so this
    # only controls whether create blocks for that first poll to finish.
    image_sync_default: bool = field(default_factory=lambda: _env("IMAGE_SYNC_DEFAULT", "true").lower() == "true")
    max_sync_wait: float = field(default_factory=lambda: float(_env("MAX_SYNC_WAIT", "300") or "300"))
    poll_interval: float = field(default_factory=lambda: float(_env("POLL_INTERVAL", "2.0") or "2.0"))
    enable_metrics: bool = field(default_factory=lambda: _env("ENABLE_METRICS", "true").lower() == "true")
    # Management uses a separate credential; generation keys never grant admin access.
    management_api_key: str | None = field(default_factory=lambda: _env("MANAGEMENT_API_KEY"))
    management_config_path: str | None = field(default_factory=lambda: _env("MANAGEMENT_CONFIG_PATH"))
    usage_state_path: str | None = field(default_factory=lambda: _env("USAGE_STATE_PATH"))
    # Cloned and designed voices, kept across restarts. Without an explicit path: voices.json beside management.json.
    voices_state_path: str | None = field(default_factory=lambda: _env("VOICES_STATE_PATH"))

    # Contributor source folders and the independent plugin installation state.
    # Without an explicit state path, use plugins.json beside management.json.
    plugins_dir: str = field(default_factory=lambda: _env("PLUGINS_DIR", "./plugins") or "./plugins")
    plugins_state_path: str | None = field(default_factory=lambda: _env("PLUGINS_STATE_PATH"))
    plugins_watch: bool = field(default_factory=lambda: _env("PLUGINS_WATCH", "true").lower() == "true")
    plugins_poll_interval: float = field(default_factory=lambda: float(_env("PLUGINS_POLL_INTERVAL", "1") or "1"))
    plugins_max_body_bytes: int = field(default_factory=lambda: int(_env("PLUGINS_MAX_BODY_BYTES", "8388608") or "8388608"))

    # Route every backend provider's *outbound* traffic and every pass-through
    # proxy's forwarder/bridge through this HTTP or SOCKS5 proxy URL (e.g.
    # ``http://proxy:3128`` or ``socks5://proxy:1080``). A backend or proxy may
    # override it individually (``extra["outbound_proxy"]`` / ProxyConfig field).
    # When unset, providers and the proxy layer connect to their upstreams
    # directly (their httpx clients keep httpx's default ``trust_env=True``, so
    # ambient ``HTTP_PROXY``/``HTTPS_PROXY`` env vars still apply — an explicit
    # ``outbound_proxy`` always wins over the env vars where it is set).
    outbound_proxy: str | None = field(default_factory=lambda: _env("OUTBOUND_PROXY"))

    # Whether the HTTP MCP server (POST /<mcp_path>) is mounted, and the path
    # it is served on. The MCP server exposes the gateway's image/video/model
    # capabilities as MCP tools that clients can call over Streamable HTTP.
    mcp_enabled: bool = field(default_factory=lambda: _env("MCP_ENABLED", "false").lower() == "true")
    mcp_path: str = field(default_factory=lambda: _env("MCP_PATH", "/mcp") or "/mcp")
    # Idle-session reaping for the stateful MCP session manager: a client that
    # initialises and then vanishes without sending DELETE would otherwise keep
    # its session (and serve-loop task) alive for the gateway's whole lifetime.
    # The SDK recommends a finite value (default 1800s / 30 min).
    mcp_session_idle_timeout: float = field(
        default_factory=lambda: float(_env("MCP_SESSION_IDLE_TIMEOUT", "1800") or "1800")
    )

    # Auto mode (docs/design/auto-mode.md): the default candidate ordering,
    # named routing profiles, per-model catalogue overrides (lifecycle, native
    # audio, prices) and whether unpriced models may serve budgeted requests.
    routing_default_optimize: str = "balanced"
    routing_profiles: dict[str, RoutingProfile] = field(default_factory=dict)
    catalog_models: dict[str, Any] = field(default_factory=dict)
    budget_allow_unpriced: bool = False

    backends: list[BackendConfig] = field(default_factory=list)
    keys: list[KeyConfig] = field(default_factory=list)
    # General pass-through proxies. Each is a domain-matched, authenticated
    # forwarder to an upstream HTTP/WebSocket service with its own account
    # pool; the same front-end bearer key + hybrid tag authorization governs
    # access. See :class:`ProxyConfig`.
    proxies: list[ProxyConfig] = field(default_factory=list)

    # -- accessors ------------------------------------------------------------ #

    def backend(self, name: str) -> BackendConfig | None:
        for b in self.backends:
            if b.name == name:
                return b
        return None

    def backends_of_type(self, type_: str) -> list[BackendConfig]:
        return [b for b in self.backends if b.type == type_]

    def key_for(self, token: str) -> KeyConfig | None:
        for k in self.keys:
            if k.enabled and k.key == token and not k.expired:
                return k
        return None

    def proxy(self, domain: str) -> ProxyConfig | None:
        for p in self.proxies:
            if p.host == domain.lower():
                return p
        return None

    @property
    def default_image_provider(self) -> str:
        """Legacy-compat name for code that still expects a single default."""
        for k in self.keys:
            if k.default_image_backend:
                return k.default_image_backend
        return self.backends[0].name if self.backends else ""

    @property
    def default_video_provider(self) -> str:
        for k in self.keys:
            if k.default_video_backend:
                return k.default_video_backend
        return self.backends[0].name if self.backends else ""

    @property
    def default_music_provider(self) -> str:
        for k in self.keys:
            if k.default_music_backend:
                return k.default_music_backend
        return self.backends[0].name if self.backends else ""

    @property
    def default_audio_provider(self) -> str:
        for key in self.keys:
            if key.default_audio_backend:
                return key.default_audio_backend
        return self.backends[0].name if self.backends else ""

    @property
    def default_transcription_provider(self) -> str:
        for key in self.keys:
            if key.default_transcription_backend:
                return key.default_transcription_backend
        return self.backends[0].name if self.backends else ""

    # -- loaders -------------------------------------------------------------- #

    @classmethod
    def from_file(cls, path: str | Path) -> "Settings":
        text = Path(path).read_text(encoding="utf-8")
        secrets = SecretStore(path)
        settings = cls._from_yaml(text, secrets=secrets)
        secrets.protect_yaml(path, text)
        return settings

    @classmethod
    def from_env(cls) -> "Settings":
        """Locate a YAML config file, else fall back to legacy env vars."""
        path = _env("MM_GATEWAY_CONFIG") or _find_config_file()
        if path:
            return cls.from_file(path)
        return cls._from_legacy_env()

    @classmethod
    def _from_yaml(cls, text: str, *, secrets: SecretStore | None = None) -> "Settings":
        import yaml  # local import so the dep is optional for env-only use

        raw = yaml.safe_load(_interpolate(text)) or {}
        if secrets is not None:
            raw = secrets.decrypt(raw, interpolate=_interpolate)
        backends = [
            BackendConfig(
                name=b["name"],
                type=b["type"],
                api_key=b.get("api_key"),
                base_url=b.get("base_url"),
                tags=list(b.get("tags") or []),
                extra=_with_outbound_proxy(dict(b.get("extra") or {}),
                                           b.get("outbound_proxy")),
                credentials=list(b.get("credentials") or []),
                enabled=_bool(b.get("enabled", True)),
                models=b.get("models"),
                model_aliases=dict(b.get("model_aliases") or {}),
            )
            for b in (raw.get("backends") or [])
        ]
        keys = [
            KeyConfig(
                id=k["id"],
                key=k["key"],
                allow_tags=list(k.get("allow_tags") or []),
                deny_tags=list(k.get("deny_tags") or []),
                allow_backends=list(k.get("allow_backends") or []),
                default_image_tag=k.get("default_image_tag"),
                default_video_tag=k.get("default_video_tag"),
                default_music_tag=k.get("default_music_tag"),
                default_audio_tag=k.get("default_audio_tag"),
                default_transcription_tag=k.get("default_transcription_tag"),
                default_image_backend=k.get("default_image_backend"),
                default_video_backend=k.get("default_video_backend"),
                default_music_backend=k.get("default_music_backend"),
                default_audio_backend=k.get("default_audio_backend"),
                default_transcription_backend=k.get("default_transcription_backend"),
                extra=dict(k.get("extra") or {}),
                budget=_key_budget(k.get("budget"), str(k["id"])),
                total_cost_limit_usd=k.get("total_cost_limit_usd"),
                total_request_limit=k.get("total_request_limit"),
                rate_limit_rpm=k.get("rate_limit_rpm"),
                expires_at=k.get("expires_at"),
                enabled=_bool(k.get("enabled", True)),
            )
            for k in (raw.get("keys") or [])
        ]
        proxies = [
            ProxyConfig(
                base_url=p["base_url"],
                tags=list(p.get("tags") or []),
                headers={str(k2): str(v2) for k2, v2 in (p.get("headers") or {}).items() if v2 is not None},
                accounts=list(p.get("accounts") or []),
                timeout=float(p.get("timeout") or 120),
                outbound_proxy=_resolve_outbound_proxy(p.get("outbound_proxy")),
                enabled=_bool(p.get("enabled", True)),
                auth_plugin=p.get("auth_plugin"),
            )
            for p in (raw.get("proxies") or [])
        ]
        def _section(name: str) -> dict:
            # A scalar like `mcp: true` (a plausible "enable mcp" shorthand)
            # would otherwise crash the later `.get(...)` calls with an opaque
            # AttributeError; coerce any non-mapping to an empty section.
            val = raw.get(name)
            return val if isinstance(val, dict) else {}

        server = _section("server")
        video = _section("video")
        music = _section("music")
        image = _section("image")
        defaults = _section("defaults")
        mcp = _section("mcp")
        routing = _section("routing")
        catalog = _section("catalog")
        budget = _section("budget")
        management = _section("management")
        voices = _section("voices")
        plugins = _section("plugins")
        return cls(
            host=str(server.get("host", _env("HOST", "0.0.0.0") or "0.0.0.0")),
            port=int(server.get("port", _env("PORT", "8000") or "8000")),
            root_path=str(server.get("root_path", _env("ROOT_PATH", "")) or "").rstrip("/"),
            log_level=str(server.get("log_level", _env("LOG_LEVEL", "INFO") or "INFO")),
            log_format=str(server.get("log_format", _env("LOG_FORMAT", "json") or "json")),
            request_timeout=float(server.get("request_timeout", _env("REQUEST_TIMEOUT", "120") or "120")),
            video_sync_default=_bool(video.get("sync_default", _env("VIDEO_SYNC_DEFAULT", "true"))),
            music_sync_default=_bool(music.get("sync_default", _env("MUSIC_SYNC_DEFAULT", "true"))),
            image_sync_default=_bool(image.get("sync_default", _env("IMAGE_SYNC_DEFAULT", "true"))),
            max_sync_wait=float(video.get("max_sync_wait", _env("MAX_SYNC_WAIT", "300") or "300")),
            poll_interval=float(video.get("poll_interval", _env("POLL_INTERVAL", "2.0") or "2.0")),
            enable_metrics=_bool(defaults.get("enable_metrics", _env("ENABLE_METRICS", "true"))),
            management_api_key=management.get("api_key", _env("MANAGEMENT_API_KEY")),
            management_config_path=management.get("config_path", _env("MANAGEMENT_CONFIG_PATH")),
            usage_state_path=budget.get("state_path", _env("USAGE_STATE_PATH")),
            voices_state_path=voices.get("state_path", _env("VOICES_STATE_PATH")),
            plugins_dir=str(plugins.get("directory", _env("PLUGINS_DIR", "./plugins"))),
            plugins_state_path=plugins.get("state_path", _env("PLUGINS_STATE_PATH")),
            plugins_watch=_bool(plugins.get("watch", _env("PLUGINS_WATCH", "true"))),
            plugins_poll_interval=float(plugins.get("poll_interval", _env("PLUGINS_POLL_INTERVAL", "1"))),
            plugins_max_body_bytes=int(plugins.get("max_body_bytes", _env("PLUGINS_MAX_BODY_BYTES", "8388608"))),
            mcp_enabled=_bool(mcp.get("enabled", _env("MCP_ENABLED", "false"))),
            mcp_path=str(mcp.get("path", _env("MCP_PATH", "/mcp") or "/mcp")),
            mcp_session_idle_timeout=float(
                mcp.get("session_idle_timeout", _env("MCP_SESSION_IDLE_TIMEOUT", "1800") or "1800")
            ),
            backends=backends,
            keys=keys,
            proxies=proxies,
            outbound_proxy=_resolve_outbound_proxy(
                raw.get("outbound_proxy") if isinstance(raw, dict) else None,
                env_fallback=True,
            ),
            routing_default_optimize=_default_optimize(routing.get("default_optimize")),
            routing_profiles=_routing_profiles(routing.get("profiles")),
            catalog_models=dict(catalog.get("models") or {}),
            budget_allow_unpriced=_bool(budget.get("allow_unpriced", False)),
        )

    @classmethod
    def _from_legacy_env(cls) -> "Settings":
        """Build backends+keys from the pre-YAML env-var layout.

        One backend per known provider type, enabled iff its ``*_API_KEY`` is
        set; a single implicit key (``env``) allows every configured backend.

        The env layout splits credentials and endpoints by modality —
        ``*_IMAGE_API_KEY`` / ``*_IMAGE_BASE_URL`` / ``*_IMAGE_MODEL`` and the
        matching ``*_VIDEO_*`` triple — so an operator can wire a provider for
        image, video, or both independently. The legacy un-split ``*_API_KEY`` /
        ``*_BASE_URL`` / ``*_MODEL`` names are still honoured as a fallback for
        each modality, so an existing deployment keeps working until it migrates.
        """
        # (type, key env pair, base_url env pair, model env pair, legacy triple,
        #  music triple). Each pair is (image_env, video_env); the image triple
        # registers/pins the served image model and the video triple the video
        # model. The music triple is (music_key_env, music_url_env,
        # music_model_env). The model env lets an operator pin/extend a backend's
        # served models (e.g. a brand-new id not yet in the provider's hardcoded
        # list) without editing code; the registry appends them to the backend's
        # image/video/music model lists at build time.
        _NO_PAIR = ("", "")   # placeholder for modality pairs a provider doesn't serve
        _NO_TRIPLE = ("", "", "")  # placeholder for modality triples a provider doesn't serve
        specs = [
            ("openai", ("OPENAI_IMAGE_API_KEY", "OPENAI_VIDEO_API_KEY"),
             ("OPENAI_IMAGE_BASE_URL", "OPENAI_VIDEO_BASE_URL"),
             ("OPENAI_IMAGE_MODEL", "OPENAI_VIDEO_MODEL"),
             ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"), _NO_TRIPLE),
            ("google", ("GOOGLE_IMAGE_API_KEY", "GOOGLE_VIDEO_API_KEY"),
             ("GOOGLE_IMAGE_BASE_URL", "GOOGLE_VIDEO_BASE_URL"),
             ("GOOGLE_IMAGE_MODEL", "GOOGLE_VIDEO_MODEL"),
             ("GOOGLE_API_KEY", "GOOGLE_BASE_URL", "GOOGLE_MODEL"),
             ("GOOGLE_MUSIC_API_KEY", "GOOGLE_MUSIC_BASE_URL", "GOOGLE_MUSIC_MODEL")),
            # Vertex AI (Gemini Enterprise Agent Platform) — same Imagen/Veo/
            # Lyria models as the AI Studio surface, reached via the
            # google-genai SDK in vertexai mode. Auth is **Application Default
            # Credentials only** (a service-account JSON key), never an API
            # key: the per-modality key/base_url pairs and the legacy un-split
            # triple are unused, so they're placeholders. The dedicated vertex
            # branch below reads VERTEX_CREDENTIALS_JSON /
            # VERTEX_CREDENTIALS_FILE / VERTEX_PROJECT / VERTEX_LOCATION and
            # registers when any of them is set — a region is optional
            # (defaults to the global endpoint). The music triple carries the
            # VERTEX_MUSIC_MODEL / VERTEX_MUSIC_BASE_URL pins (its key env is a
            # placeholder — Vertex never uses an API key).
            ("vertex", _NO_PAIR, _NO_PAIR,
             ("VERTEX_IMAGE_MODEL", "VERTEX_VIDEO_MODEL"),
             _NO_TRIPLE,
             ("VERTEX_MUSIC_API_KEY", "VERTEX_MUSIC_BASE_URL", "VERTEX_MUSIC_MODEL")),
            ("xai", ("XAI_IMAGE_API_KEY", "XAI_VIDEO_API_KEY"),
             ("XAI_IMAGE_BASE_URL", "XAI_VIDEO_BASE_URL"),
             ("XAI_IMAGE_MODEL", "XAI_VIDEO_MODEL"),
             ("XAI_API_KEY", "XAI_BASE_URL", "XAI_MODEL"), _NO_TRIPLE),
            ("volcengine", ("ARK_IMAGE_API_KEY", "ARK_VIDEO_API_KEY"),
             ("ARK_IMAGE_BASE_URL", "ARK_VIDEO_BASE_URL"),
             ("ARK_IMAGE_MODEL", "ARK_VIDEO_MODEL"),
             ("ARK_API_KEY", "ARK_BASE_URL", "ARK_MODEL"), _NO_TRIPLE),
            ("flux", ("FLUX_IMAGE_API_KEY", "FLUX_VIDEO_API_KEY"),
             ("FLUX_IMAGE_BASE_URL", "FLUX_VIDEO_BASE_URL"),
             ("FLUX_IMAGE_MODEL", "FLUX_VIDEO_MODEL"),
             ("RUNAPI_API_KEY", "FLUX_BASE_URL", "FLUX_MODEL"), _NO_TRIPLE),
            ("openrouter", ("OPENROUTER_IMAGE_API_KEY", "OPENROUTER_VIDEO_API_KEY"),
             ("OPENROUTER_IMAGE_BASE_URL", "OPENROUTER_VIDEO_BASE_URL"),
             ("OPENROUTER_IMAGE_MODEL", "OPENROUTER_VIDEO_MODEL"),
             ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "OPENROUTER_MODEL"), _NO_TRIPLE),
            ("dashscope", ("DASHSCOPE_IMAGE_API_KEY", "DASHSCOPE_VIDEO_API_KEY"),
             ("DASHSCOPE_IMAGE_BASE_URL", "DASHSCOPE_VIDEO_BASE_URL"),
             ("DASHSCOPE_IMAGE_MODEL", "DASHSCOPE_VIDEO_MODEL"),
             ("DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL", "DASHSCOPE_MODEL"), _NO_TRIPLE),
            ("stability", ("STABILITY_IMAGE_API_KEY", "STABILITY_VIDEO_API_KEY"),
             ("STABILITY_IMAGE_BASE_URL", "STABILITY_VIDEO_BASE_URL"),
             ("STABILITY_IMAGE_MODEL", "STABILITY_VIDEO_MODEL"),
             ("STABILITY_API_KEY", "STABILITY_BASE_URL", "STABILITY_MODEL"), _NO_TRIPLE),
            # Vidu: https://api.vidu.com by default; mainland-China accounts set VIDU_BASE_URL=https://api.vidu.cn.
            ("vidu", ("VIDU_IMAGE_API_KEY", "VIDU_VIDEO_API_KEY"),
             ("VIDU_IMAGE_BASE_URL", "VIDU_VIDEO_BASE_URL"),
             ("VIDU_IMAGE_MODEL", "VIDU_VIDEO_MODEL"),
             ("VIDU_API_KEY", "VIDU_BASE_URL", "VIDU_MODEL"), _NO_TRIPLE),
            # Music-only providers. They carry no image/video triple.
            ("elevenlabs", _NO_PAIR, _NO_PAIR, _NO_PAIR,
             ("ELEVENLABS_API_KEY", "ELEVENLABS_BASE_URL", "ELEVENLABS_MODEL"),
             ("ELEVENLABS_MUSIC_API_KEY", "ELEVENLABS_MUSIC_BASE_URL", "ELEVENLABS_MUSIC_MODEL")),
            ("minimax", ("", "MINIMAX_VIDEO_API_KEY"),
             ("", "MINIMAX_VIDEO_BASE_URL"),
             ("", "MINIMAX_VIDEO_MODEL"),
             ("MINIMAX_API_KEY", "MINIMAX_BASE_URL", "MINIMAX_MODEL"),
             ("MINIMAX_MUSIC_API_KEY", "MINIMAX_MUSIC_BASE_URL", "MINIMAX_MUSIC_MODEL")),
            ("udioapi", _NO_PAIR, _NO_PAIR, _NO_PAIR,
             ("UDIOAPI_API_KEY", "UDIOAPI_BASE_URL", "UDIOAPI_MODEL"),
             ("UDIOAPI_MUSIC_API_KEY", "UDIOAPI_MUSIC_BASE_URL", "UDIOAPI_MUSIC_MODEL")),
            ("mureka", _NO_PAIR, _NO_PAIR, _NO_PAIR,
             ("MUREKA_API_KEY", "MUREKA_BASE_URL", "MUREKA_MODEL"),
             ("MUREKA_MUSIC_API_KEY", "MUREKA_MUSIC_BASE_URL", "MUREKA_MUSIC_MODEL")),
            ("acestep", _NO_PAIR, _NO_PAIR, _NO_PAIR,
             ("ACESTEP_API_KEY", "ACESTEP_BASE_URL", "ACESTEP_MODEL"),
             ("ACESTEP_MUSIC_API_KEY", "ACESTEP_MUSIC_BASE_URL", "ACESTEP_MUSIC_MODEL")),
        ]
        # Per-backend outbound-proxy env: ``<NAME>_OUTBOUND_PROXY`` (resolved
        # from the legacy key env's stem) routes that one backend's outbound
        # traffic through a proxy, overriding the global ``OUTBOUND_PROXY``.
        def _backend_outbound_proxy(key_env: str | None, legacy: str) -> str | None:
            if key_env:
                stem = key_env[: -len("_API_KEY")] if key_env.endswith("_API_KEY") else key_env
                v = _env(f"{stem}_OUTBOUND_PROXY")
                if v:
                    return v
            return _env(f"{legacy[: -len('_API_KEY')] if legacy.endswith('_API_KEY') else legacy}_OUTBOUND_PROXY")

        backends: list[BackendConfig] = []
        for (type_, (img_key_env, vid_key_env), (img_url_env, vid_url_env),
             (img_model_env, vid_model_env), (legacy_key, legacy_url, legacy_model),
             (mus_key_env, mus_url_env, mus_model_env)) in specs:
            # Resolve each modality's key/url/model, preferring the split
            # *_IMAGE_* / *_VIDEO_* / *_MUSIC_* env over the legacy un-split *_* name.
            img_key = _env(img_key_env) or _env(legacy_key)
            vid_key = _env(vid_key_env) or _env(legacy_key)
            mus_key = _env(mus_key_env) or _env(legacy_key)
            # Vertex AI authenticates with Application Default Credentials (a
            # service-account JSON key), NOT an API key. The key content comes
            # from VERTEX_CREDENTIALS_JSON (raw JSON, e.g. a CI secret) or
            # VERTEX_CREDENTIALS_FILE (a path, e.g. a YAML deployment); absent
            # both, the SDK falls back to ambient ADC (GOOGLE_APPLICATION_
            # CREDENTIALS / metadata server). A region (VERTEX_LOCATION) is
            # optional — unset, the provider defaults to the "global" endpoint
            # (the one Lyria 3 requires). No other backend type has an ADC path,
            # so for them a key is still required.
            if type_ == "vertex":
                project = _env("VERTEX_PROJECT")
                location = _env("VERTEX_LOCATION")
                cred_json = _env("VERTEX_CREDENTIALS_JSON")
                cred_file = _env("VERTEX_CREDENTIALS_FILE")
                # Registered when any Vertex signal is set. Credentials resolve
                # at build time (the adapter raises ProviderNotConfiguredError if
                # none of the key sources nor ambient ADC are available), so an
                # operator who only sets VERTEX_PROJECT still gets a build
                # attempt that may succeed via ambient ADC.
                if not (cred_json or cred_file or project or location):
                    continue
                extra: dict[str, Any] = {}
                if cred_json:
                    extra["credentials_json"] = cred_json
                if cred_file:
                    extra["credentials_file"] = cred_file
                if project:
                    extra["project"] = project
                if location:
                    extra["location"] = location
                img_model = _env(img_model_env)
                vid_model = _env(vid_model_env)
                mus_model = _env(mus_model_env)
                if img_model:
                    extra["image_model"] = img_model
                if vid_model:
                    extra["video_model"] = vid_model
                if mus_model:
                    extra["music_model"] = mus_model
                # Operator-pinned regional hosts. The provider reads the image
                # base from ``backend.base_url`` and the video/music bases from
                # ``extra["video_base_url"]`` / ``extra["music_base_url"]``
                # (each falling back to the image base), mirroring the google
                # adapter. So ``base_url`` gets the image pin (if any) and the
                # video/music pins are recorded only when they differ from it.
                img_base = _env("VERTEX_IMAGE_BASE_URL") or _env("VERTEX_BASE_URL")
                vid_base = _env("VERTEX_VIDEO_BASE_URL")
                mus_base = _env("VERTEX_MUSIC_BASE_URL")
                base_url = img_base
                if vid_base and vid_base != img_base:
                    extra["video_base_url"] = vid_base
                if mus_base and mus_base != img_base:
                    extra["music_base_url"] = mus_base
                _with_outbound_proxy(extra, _env("VERTEX_OUTBOUND_PROXY"))
                backends.append(BackendConfig(
                    name=type_, type=type_, api_key=None,
                    base_url=base_url, tags=[], extra=extra,
                ))
                continue
            # A backend is registered iff at least one modality carries a key.
            # The plural *_API_KEYS variants also count: an operator may set only
            # the multi-account list (no singular key), so the plural blob is the
            # configured gate in that case and the first listed key becomes the
            # default account.
            api_key = img_key or vid_key or mus_key
            creds = _credential_list(
                _env_plural(img_key_env)
                or _env_plural(vid_key_env)
                or _env_plural(mus_key_env)
                or _env_plural(legacy_key)
            )
            if not api_key:
                if creds:
                    # Only the plural list is set — the first key is the default.
                    api_key = _cred_api_key(creds[0]) or None
                else:
                    continue
            base_url = _env(img_url_env) or _env(legacy_url) or _env(vid_url_env) or _env(mus_url_env)
            extra: dict[str, Any] = {}
            img_model = _env(img_model_env) or _env(legacy_model)
            vid_model = _env(vid_model_env)
            mus_model = _env(mus_model_env) or (_env(legacy_model) if not (img_model or vid_model) else None)
            if img_model:
                extra["image_model"] = img_model
            if vid_model:
                extra["video_model"] = vid_model
            if mus_model:
                extra["music_model"] = mus_model
            if _env(vid_url_env) and _env(vid_url_env) != base_url:
                extra["video_base_url"] = _env(vid_url_env)
            if _env(mus_url_env) and _env(mus_url_env) != base_url:
                extra["music_base_url"] = _env(mus_url_env)
            # Per-backend outbound proxy: ``<NAME>_OUTBOUND_PROXY`` (resolved
            # from the modality key env's stem, falling back to the legacy
            # backend-level stem) overrides the global ``OUTBOUND_PROXY``.
            _with_outbound_proxy(extra, _backend_outbound_proxy(img_key_env, legacy_key))
            # creds (the multi-account list) was resolved above as part of the
            # configured gate; pass it through so the registry builds one
            # provider per credential.
            backends.append(BackendConfig(
                name=type_, type=type_, api_key=api_key,
                base_url=base_url, tags=[], extra=extra,
                credentials=creds,
            ))
        for speech_type in ("openai", "elevenlabs", "minimax", "azure", "google", "dashscope", "fish"):
            prefix = speech_type.upper()

            def audio_env(name: str, prefix: str = prefix) -> str | None:
                # <PROVIDER>_TTS_* is a synonym of <PROVIDER>_AUDIO_* (the AUDIO spelling wins).
                return _env(f"{prefix}_AUDIO_{name}") or _env(f"{prefix}_TTS_{name}")

            speech_key = audio_env("API_KEY")
            speech_creds = _credential_list(audio_env("API_KEYS"))
            if speech_type == "azure" and not speech_key and not speech_creds:
                speech_key = _env("AZURE_API_KEY") or _env("SPEECH_KEY")
                speech_creds = _credential_list(_env("AZURE_API_KEYS"))
            if speech_type == "fish" and not speech_key and not speech_creds:
                # Fish Audio's own SDK reads FISH_API_KEY; the gateway accepts it too (and FISH_API_KEYS).
                speech_key = _env("FISH_API_KEY")
                speech_creds = _credential_list(_env("FISH_API_KEYS"))
            if not speech_key and speech_creds:
                speech_key = _cred_api_key(speech_creds[0])
            # Voice design may have its own endpoint, key and (an aggregator's) model name; the key must reach the
            # same upstream account as speech, which speaks the designed voices. A design key alone makes the
            # backend.
            design_key = _env(f"{prefix}_VOICE_DESIGN_API_KEY")
            design_extra = {name: value for name, value in (
                ("voice_design_base_url", _env(f"{prefix}_VOICE_DESIGN_BASE_URL")),
                ("voice_design_model", _env(f"{prefix}_VOICE_DESIGN_MODEL")),
            ) if value}
            speech_base = audio_env("BASE_URL")
            if not speech_key and not speech_creds and design_key:
                speech_key, speech_base = design_key, speech_base or design_extra.get("voice_design_base_url")
            elif design_key and design_key != speech_key:
                design_extra["voice_design_api_key"] = design_key
            speech_model = audio_env("MODEL")
            speech_extra = {"audio_only": True, **design_extra}
            if speech_type == "azure":
                region = _env("AZURE_AUDIO_REGION") or _env("AZURE_REGION") or _env("SPEECH_REGION")
                if region:
                    speech_extra["region"] = region
            if speech_model:
                speech_extra["audio_model"] = speech_model
            _with_outbound_proxy(speech_extra, audio_env("OUTBOUND_PROXY") or _env(f"{prefix}_OUTBOUND_PROXY"))
            if speech_key:
                backends.append(BackendConfig(
                    name=f"{speech_type}-audio", type=speech_type, api_key=speech_key,
                    base_url=speech_base or _env(f"{prefix}_BASE_URL")
                             or (_env("SPEECH_ENDPOINT") if speech_type == "azure" else None),
                    extra=speech_extra, credentials=speech_creds,
                ))
            elif not speech_creds:
                for existing in backends:
                    if existing.type == speech_type:
                        existing.extra.update(design_extra)
                        if speech_model:
                            existing.extra["audio_model"] = speech_model
                        if speech_base:
                            existing.extra["audio_base_url"] = speech_base
        # Transcription (speech-to-text): <PROVIDER>_TRANSCRIPTION_* (also spelled _ASR_* or _STT_*; TRANSCRIPTION
        # wins, then ASR). A key makes a transcription-only backend, <type>-transcription; without one, the backends
        # already configured for the provider transcribe too, and _MODEL / _BASE_URL extend or redirect theirs.
        for asr_type, prefix in _TRANSCRIPTION_ENV:
            def asr_env(name: str, prefix: str = prefix) -> str | None:
                return (_env(f"{prefix}_TRANSCRIPTION_{name}") or _env(f"{prefix}_ASR_{name}")
                        or _env(f"{prefix}_STT_{name}"))

            asr_key = asr_env("API_KEY")
            asr_creds = _credential_list(asr_env("API_KEYS"))
            if not asr_key and asr_creds:
                asr_key = _cred_api_key(asr_creds[0])
            asr_base, asr_model = asr_env("BASE_URL"), asr_env("MODEL")
            asr_extra: dict[str, Any] = {"transcription_only": True}
            if asr_type == "azure":
                region = (asr_env("REGION") or _env("AZURE_AUDIO_REGION") or _env("AZURE_REGION")
                          or _env("SPEECH_REGION"))
                if region:
                    asr_extra["region"] = region
            for name, extra_key in _TRANSCRIPTION_EXTRA_ENV.get(asr_type, {}).items():
                if value := asr_env(name):
                    asr_extra[extra_key] = value
            if asr_model:
                asr_extra["transcription_model"] = asr_model
            _with_outbound_proxy(asr_extra, asr_env("OUTBOUND_PROXY") or _env(f"{prefix}_OUTBOUND_PROXY"))
            if asr_key:
                backends.append(BackendConfig(
                    name=f"{asr_type}-transcription", type=asr_type, api_key=asr_key,
                    base_url=asr_base, extra=asr_extra, credentials=asr_creds,
                ))
            elif asr_model or asr_base:
                for existing in backends:
                    if existing.type == asr_type:
                        if asr_model:
                            existing.extra["transcription_model"] = asr_model
                        if asr_base:
                            existing.extra["transcription_base_url"] = asr_base
        # General pass-through proxy from PROXY_API_KEY. The Gemini Live (AI
        # Studio) WebSocket API is a raw upstream the generation contract does
        # not translate, so it fronts the general /proxy/<domain>/ surface. The
        # default upstream is the AI Studio Generative Language host; an operator
        # can override the root with PROXY_BASE_URL. The credential is set
        # directly on the account's headers (x-goog-api-key), so the proxy needs
        # no per-provider auth config — whatever header Google expects is just a
        # header. The SDK's own x-goog-api-key on the front-end handshake is
        # dropped by _DROP_CLIENT_HEADERS and replaced with this account key. A
        # WS upgrade is auto-detected from the client's Upgrade header, so no
        # websocket flag: /proxy/<domain>/ws/... bridges to wss://<host>/ws/...
        proxies: list[ProxyConfig] = []
        proxy_key = _env("PROXY_API_KEY")
        if proxy_key:
            proxies.append(ProxyConfig(
                base_url=_env("PROXY_BASE_URL") or "https://generativelanguage.googleapis.com",
                tags=[],
                headers={},
                accounts=[{"headers": {"x-goog-api-key": proxy_key}}],
                timeout=120.0,
                outbound_proxy=_resolve_outbound_proxy(
                    _env("PROXY_OUTBOUND_PROXY"), env_fallback=True),
            ))
        # An implicit key authorises all configured backends. If the operator
        # sets GATEWAY_API_KEY, that becomes the required token; otherwise the
        # gateway is open (token matches anything, incl. absent). The key's
        # allow_backends also carries every proxy's domain so the front-end
        # bearer key can use it (usable_proxies checks allow_backends by domain,
        # mirroring backends; the env key sets no allow_tags, so tag-intersection
        # alone would not authorize a tagged proxy).
        token = _env("GATEWAY_API_KEY") or ""
        keys = [KeyConfig(
            id="env", key=token,
            total_cost_limit_usd=float(cost) if (cost := _env("GATEWAY_TOTAL_COST_LIMIT_USD")) else None,
            total_request_limit=int(total) if (total := _env("GATEWAY_TOTAL_REQUEST_LIMIT")) else None,
            rate_limit_rpm=int(rpm) if (rpm := _env("GATEWAY_RATE_LIMIT_RPM")) else None,
            expires_at=_env("GATEWAY_API_KEY_EXPIRES_AT"),
            allow_backends=[b.name for b in backends] + [p.host for p in proxies],
            default_image_backend=_env("DEFAULT_IMAGE_PROVIDER"),
            default_video_backend=_env("DEFAULT_VIDEO_PROVIDER"),
            default_music_backend=_env("DEFAULT_MUSIC_PROVIDER"),
            default_audio_backend=_env("DEFAULT_AUDIO_PROVIDER"),
            default_transcription_backend=_env("DEFAULT_TRANSCRIPTION_PROVIDER"),
        )]
        return cls(
            backends=backends, keys=keys, proxies=proxies,
            outbound_proxy=_env("OUTBOUND_PROXY"),
        )


def _default_optimize(value: Any) -> str:
    mode = str(value or "balanced")
    if mode not in OPTIMIZE_MODES:
        raise ValueError(f"routing.default_optimize must be one of {', '.join(OPTIMIZE_MODES)}")
    return mode


def _find_config_file() -> str | None:
    for candidate in ("./mm-gateway.yaml", "./mm-gateway.yml", "/etc/mm-gateway/config.yaml"):
        if Path(candidate).exists():
            return candidate
    return None


# -- credential-entry helpers (multi-account backends) ---------------------- #


def _cred_id(cred: Any, index: int) -> str:
    """A credential entry's account id (``id``/``name`` or ``account-<i>``)."""
    if isinstance(cred, dict):
        for k in ("id", "name", "account"):
            v = cred.get(k)
            if v:
                return str(v)
    return f"account-{index}"


def _cred_api_key(cred: Any) -> str | None:
    """Extract an API key from a credential entry (dict or bare string)."""
    if isinstance(cred, str):
        return cred or None
    if isinstance(cred, dict):
        v = cred.get("api_key") or cred.get("key")
        return v or None
    return None


def _cred_base_url(cred: Any) -> str | None:
    """Extract a base_url override from a credential entry."""
    if isinstance(cred, dict):
        return cred.get("base_url")
    return None


# Providers that transcribe with an API key, and the stem of their transcription environment variables (Vertex
# transcribes with its service account, Volcengine's Ark backend with the Ark key: neither needs one of its own).
_TRANSCRIPTION_ENV = (
    ("openai", "OPENAI"), ("xai", "XAI"), ("openrouter", "OPENROUTER"), ("elevenlabs", "ELEVENLABS"),
    ("fish", "FISH"), ("google", "GOOGLE"), ("azure", "AZURE"), ("dashscope", "DASHSCOPE"), ("minimax", "MINIMAX"),
    ("volcengine", "VOLCENGINE"),
)
# Provider settings a transcription-only backend also takes from its environment: variable suffix -> ``extra`` key.
# Doubao Speech's older console pairs an app key with the access key (then the API key).
_TRANSCRIPTION_EXTRA_ENV: dict[str, dict[str, str]] = {"volcengine": {"APP_KEY": "speech_app_key"}}


def _env_plural(name: str | None) -> str | None:
    """Read the plural ``<NAME>S`` env var (multi-account key list)."""
    if not name:
        return None
    return _env(f"{name}S")


def _credential_list(raw: str | None) -> list[dict[str, Any]]:
    """Parse a comma/newline-separated multi-account key blob into credentials.

    Whitespace-only entries are dropped; the remaining tokens each become a
    bare ``{"api_key": token}`` credential entry (account ids auto-assigned by
    :meth:`BackendConfig.accounts`). Returns ``[]`` (single-account default)
    when the blob is empty — preserving the legacy single-key behaviour.
    """
    if not raw:
        return []
    keys = [t.strip() for t in raw.replace("\n", ",").split(",") if t.strip()]
    return [{"api_key": k} for k in keys]


_INTERP = ENV_PATTERN


def _interpolate(text: str) -> str:
    """Replace ``${ENV}`` and ``${ENV:default}`` with environment values."""
    def repl(m: re.Match) -> str:
        name, default = m.group(1), m.group(2)
        return os.environ.get(name, default if default is not None else m.group(0))

    return _INTERP.sub(repl, text)


def _bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).lower() == "true"


def _resolve_outbound_proxy(value: Any, *, env_fallback: bool = False) -> str | None:
    """Normalise an outbound-proxy URL from config to ``str | None``.

    An explicit non-empty value wins; an empty/None value means "not set here".
    When ``env_fallback`` is set (the global setting only), a YAML-omitted
    global proxy falls back to the ``OUTBOUND_PROXY`` env var, so an operator
    can set the global proxy without a YAML file at all.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return _env("OUTBOUND_PROXY") if env_fallback else None
    return str(value).strip() or None


def _with_outbound_proxy(extra: dict[str, Any], value: Any) -> dict[str, Any]:
    """Fold a backend-level ``outbound_proxy`` field into its ``extra``.

    A backend may declare the proxy either as a top-level ``outbound_proxy``
    field or nested under ``extra.outbound_proxy``; both land on
    ``extra["outbound_proxy"]`` for the provider to read. An explicit
    ``extra.outbound_proxy`` wins over the top-level shorthand so nothing
    surprising happens when both are present. ``None`` (e.g. an unset
    ``${ENV:}``) is dropped so an unset value leaves no ``"None"`` string.
    """
    resolved = _resolve_outbound_proxy(value)
    if resolved is not None:
        extra.setdefault("outbound_proxy", resolved)
    else:
        # A null shorthand should not override an explicit extra value, but it
        # must not inject a literal "None" either.
        extra.pop("outbound_proxy", None)
    return extra
