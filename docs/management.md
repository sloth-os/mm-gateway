# Management API and console

The management surface controls the running gateway's backends, generation keys,
pass-through proxies, routing profiles, catalogue overrides and outbound proxy.
It also exposes task snapshots, per-key usage, counters, duration summaries and
provider/account selection health. It is separate from the provider-neutral media API.

## Enable management

Management endpoints are always included in OpenAPI so generated clients have a
stable contract. Requests require `Authorization: Bearer <management-token>`.
Set `MANAGEMENT_API_KEY`, or add this section to the base YAML configuration:

```yaml
management:
  api_key: ${MANAGEMENT_API_KEY}
  config_path: ${MANAGEMENT_CONFIG_PATH:}
```

Docker Compose supplies the default admin token `mm-gateway-admin` and needs no
`GATEWAY_API_KEY`. Its initial generation key, `env`, has an empty token and
allows unauthenticated generation. To require tokens, edit that key in the
console or replace it with your own keys; adding a key while leaving the open
key enabled keeps unauthenticated access available.

An unset admin token disables management access. Ordinary generation keys and
empty/open generation keys do not authorize management. `/health` and the
existing `/metrics` Prometheus endpoint keep their existing public access rules.
`defaults.enable_metrics: false` disables metrics exposition, including the
structured management metrics view.

Docker builds include the console at `/admin/`. For a source checkout, run
`npm ci` and `npm run build` in `web/` before starting the gateway. This writes
the static console to `mm_gateway/server/static/admin/`; Python wheels built
afterward include those files. All console API traffic uses the same origin.

## Caddy and subpath deployments

The same frontend build works at `/admin/` and at, for example,
`/gateway/admin/`. Assets use relative URLs; the SDK and API documentation link
derive the gateway prefix from the console URL at runtime. No frontend rebuild
or build-time path setting is needed when the prefix changes.

When Caddy strips a prefix with [`handle_path`](https://caddyserver.com/docs/caddyfile/directives/handle_path),
set the gateway's `ROOT_PATH` to that prefix so redirects and the API docs use
the public URL. For example, start the gateway with:

```bash
ROOT_PATH=/gateway MANAGEMENT_API_KEY=your-admin-token mm-gateway
```

Or configure it in YAML:

```yaml
server:
  root_path: /gateway
```

Use this Caddyfile and open `https://example.com/gateway/admin/`:

```caddyfile
example.com {
    redir /gateway /gateway/admin/ 308

    handle_path /gateway/* {
        reverse_proxy 127.0.0.1:8000
    }
}
```

Replace `/gateway` in both settings with your prefix; nested prefixes such as
`/tools/gateway` work too. Proxy the entire gateway under that prefix so the
console, `/v1`, `/metrics`, `/docs` and `/openapi.json` share the same base URL.
`ROOT_PATH` defaults to empty for root deployments. If you launch Uvicorn
directly instead of `mm-gateway`, also pass `--root-path /gateway` so its ASGI
request paths include the prefix. See [FastAPI's proxy documentation](https://fastapi.tiangolo.com/advanced/behind-a-proxy/).

## Read and change configuration

`GET /v1/management/config` returns:

```json
{
  "revision": "opaque-revision",
  "persistent": true,
  "config": {
    "backends": [],
    "keys": [],
    "proxies": [],
    "routing_default_optimize": "balanced",
    "routing_profiles": {},
    "catalog_models": {},
    "budget_allow_unpriced": false,
    "outbound_proxy": null
  }
}
```

The response includes `ETag: "opaque-revision"` and `Cache-Control: no-store`.
API tokens, credential material, all proxy header values and URLs containing
authentication are replaced with `[redacted]`. Management request bodies are
excluded from HTTP body logs, and validation errors omit secret-bearing inputs.

To change the complete configuration, send only the `config` object to
`PUT /v1/management/config`, with the current `ETag` in `If-Match`. A full
replacement removes resources omitted from the supplied configuration. The
console exposes this operation for routing settings and uses the individual
resource endpoints for backend/key/proxy edits:

| Endpoint | Mutation |
| --- | --- |
| `PUT /v1/management/backends/{name}` | Create or replace a named backend |
| `DELETE /v1/management/backends/{name}` | Remove the backend |
| `PUT /v1/management/keys/{key_id}` | Create or replace a generation key |
| `DELETE /v1/management/keys/{key_id}` | Revoke and remove the generation key |
| `PUT /v1/management/proxies/{domain}` | Create or replace the upstream-domain proxy |
| `DELETE /v1/management/proxies/{domain}` | Remove the proxy |

These operations also require `If-Match` and return the complete updated,
redacted configuration with a new revision. An absent revision returns `428`;
a stale revision returns `412`. Reload and review the current configuration
before resubmitting an edit. The API does not accept `If-Match: *`.

Preserve an existing secret by sending `[redacted]` in the same field on the
same resource/account identity. Send a new value to rotate it or `null` to
clear an optional credential. Named credential and proxy account pools preserve
secrets when reordered. A placeholder on a new resource is rejected. In the
console's secret input fields, leaving an existing secret blank preserves it;
the Full JSON editor supports explicit clearing and every configuration field.

Backends, keys and proxies accept `enabled: false`. Disabling a backend removes
it from new routing; disabling a key revokes its authentication immediately.
Backend initialization and catalogue validation complete before configuration is
published. Invalid changes or a failed persistent write leave the previous
runtime configuration and revision intact. Unchanged backends retain their SDK
clients. Background monitors for already accepted tasks keep their owning
provider client, and administrative observation never initiates provider polling.

### Active models, discovery and aliases

The backend editor shows built-in models for the selected provider, can **List
models from backend**, and accepts a **Manual model ID** for new releases. Choose
the model's modality (image, video, music or audio), activate the models you want,
then save. Upstream discovery reads the draft credentials and Base URL without
saving configuration. Existing redacted credentials are resolved on the server;
the browser never receives them. Account pools use the first account with an API
key. Fetching a list never activates models automatically.

`GET /v1/management/backend-types/{provider_type}/models` returns built-in model
IDs by supported modality without requiring provider credentials.
`POST /v1/management/backends/discover-models` accepts a `ManagedBackend` draft
and returns `data: [{"id": "...", "modalities": ["image"]}]`. Unknown model
modalities are returned as an empty list, so the operator chooses the appropriate
generation endpoint. Both endpoints require the management token.

Discovery supports the standard `/models` response (`data`), Google-style
`models` responses and plain arrays. Defaults are supplied for OpenAI,
OpenRouter, Google, xAI, Volcengine and ElevenLabs, with provider-specific auth
headers and pagination. A custom Base URL is supported. For a compatible
service with a different model-list path, set provider options, for example:

```json
{
  "models_path": "available-models",
  "models_headers": {"X-Project": "my-project"}
}
```

Paths are relative to the Base URL. Header values are redacted and encrypted
like other credentials. Providers without a models API can use built-in or
manual model selection. Discovery failures leave the draft available for editing.

The `models` field is the authoritative backend allowlist. `null` (the default)
keeps the adapter's default model behavior; an explicit mapping enables only
the listed model IDs for each modality. Missing modalities and empty lists
disable generation for those modalities. `{}` disables all models. The allowlist
applies to public model lists, limits, explicit requests, aliases, estimates and
automatic routing. An explicit backend selection cannot bypass it. To keep an
approved set fixed as the gateway's built-in catalog grows, turn off **Use
provider defaults** and save an explicit selection.

For example, this backend enables one image model and gives it a stable alias:

```json
{
  "name": "images-production",
  "type": "openai",
  "api_key": "<provider-api-key>",
  "tags": ["production"],
  "models": {"image": ["gpt-image-1"]},
  "model_aliases": {"company-image": "gpt-image-1"}
}
```

A client can submit:

```json
{
  "model": "company-image",
  "input": [{"type": "text", "text": "A watercolor landscape"}]
}
```

The gateway sends `model: gpt-image-1` to `images-production`. The public task
continues to name `company-image`; limits, cost estimates and lifecycle use the
target model. Aliases appear in `/v1/models` only for keys allowed to use their
backend. An alias is tied to its named backend, so another account/backend of
the same provider type cannot serve it accidentally. Built-in gateway aliases
also respect explicit allowlists.

To release a new model, add its ID manually or discover it, activate it, then
change the alias target. Existing clients keep using the alias. Alias names
must be unique across backends and cannot conflict with active model IDs or
built-in aliases. Targets must be active upstream model IDs; alias chains and
`auto` aliases are rejected. Remove an alias before deactivating its target.
Disabling or removing the backend also removes its aliases from access.

These same `models` and `model_aliases` fields work in YAML backend entries and
persist through management overlay restarts. Configuration examples in the
console explain backend pools, key permissions and budgets, proxy accounts,
routing profiles, catalog overrides and model aliases alongside the controls.

## Persistence and deployment

`MANAGEMENT_CONFIG_PATH` (or YAML `management.config_path`) selects a JSON
overlay. Successful writes use a temporary file, `fsync` and atomic replacement;
the file has mode `0600` and contains encrypted credentials. On startup the
overlay replaces the managed portion of the base environment/YAML settings.
The admin token and server settings continue to come from the base configuration.
To return to the base configuration, stop the gateway and remove the overlay.

If no path is configured, changes are process-local and disappear on restart.
The console shows this persistence mode. A Docker deployment can mount a volume
and set, for example, `MANAGEMENT_CONFIG_PATH=/app/data/management.json`.
The image creates `/app/data` with ownership for its runtime user, so a named
volume mounted there inherits a writable directory on first use.

Cloned and designed voices are kept in `voices.json` in the same directory
(`VOICES_STATE_PATH`, or YAML `voices.state_path`, names another file), so their
`voice_...` ids still speak after a restart. Back it up with the configuration: the
provider keeps the voices, but only this file knows which gateway id is which.
See [voices outlive the gateway](design/audio.md#voices-outlive-the-gateway).

### Credential storage

Startup automatically migrates plaintext credentials in the base YAML and any
existing JSON overlay. Console/API writes encrypt credentials before replacing
the overlay. This covers backend API keys, named and shorthand account pools,
service-account JSON, nested authentication/password/token fields, all proxy
header values, and URLs with authentication. Generation keys and inline admin
tokens are protected too. Providers use the decrypted values in memory;
management responses continue to return `[redacted]`.

Encrypted values use the `enc:v1:` prefix and
[Fernet authenticated encryption](https://cryptography.io/en/latest/fernet/).
The gateway automatically creates `.mm-gateway.key` in the configuration file's
directory, with mode `0600`. YAML and overlays in different directories each
use their directory's key unless `MM_GATEWAY_SECRET_KEY_FILE` selects a shared
key location. This key is independent of generation and management API tokens.
No encryption key needs to be supplied for the first start.

Compose sets `MM_GATEWAY_SECRET_KEY_FILE=/app/data/.mm-gateway.key`, so the key
and overlay both survive container recreation in `mm-gateway-data`. Back up the
key along with the configuration; restoring encrypted configuration requires
the matching key. A missing/invalid key or modified ciphertext stops startup
without replacing the encrypted file or generating a replacement key. A failed
encryption or save rejects a management edit and preserves its runtime revision.

The configuration directory must be writable for plaintext migration. Mount a
directory rather than a single config file so atomic replacement can succeed;
already encrypted YAML or YAML containing only environment references can be
mounted read-only with a readable key. Direct `${ENV}` and `${ENV:}` references remain
in the file without copying resolved environment secrets into it. Inline
fallback secrets in `${ENV:secret}` and mixed templates such as `Bearer ${ENV}`
are encrypted and still honor environment overrides. Referenced external
credential files and `.env` files are not rewritten.

You can paste a new plaintext credential over an encrypted value and restart;
it will be encrypted again. Back up the config and key together before moving
them. Unrelated YAML comments and formatting are retained during ordinary
migration; configurations using YAML anchors, aliases or explicit tags are
serialized again to preserve their types and values.

Use one gateway worker for live management. Multiple workers or replicas have
independent registries, metrics, task stores, ledgers and configuration revisions;
the overlay is not a shared or broadcast control plane. Task and usage history
remains process-local with the default stores, even when configuration is persisted.

## Observability endpoints

- `GET /v1/management/status`: process uptime, configured backend types,
  active/configured/enabled state, account ids, models, proxies, key counts and
  task totals by lifecycle state.
- `GET /v1/management/metrics`: timestamped counters and duration summaries
  (`count`, `sum`, `min`, `max`, `mean`), plus live account selection health.
  Counter and duration storage holds aggregates rather than one entry per
  observation. Selection success and attempts are time-decayed values;
  cooldowns and EWMA latency match the auto-router's selection store.
- `GET /v1/management/tasks`: cached task summaries with public task id, owner,
  backend, model, modality, status and timestamps. Prompts and output media are
  omitted. Filter by `modality`, `status`, `key_id` and `backend`; paginate with
  `offset` and `limit` (1–200, default 50), newest first.
- `GET /v1/management/usage`: the cost ledger's current budget period, spend,
  reservations, scope and model breakdown for every configured key. Optionally
  filter with `key_id`.

HTTP counters use route templates as labels rather than individual task ids.
Provider-call duration statistics and async task statistics keep their existing
metric names. The console has explicit empty states until real activity occurs.
Its default refresh interval is ten seconds and pauses while the tab is hidden.
Overview health badges show active cooldowns, unobserved accounts, and degraded
health when the observed success rate is below 90%; the metrics view shows the
underlying rates and latencies.

## TypeScript SDK and frontend development

The console's **Plugin Store** manages contributor packages, GitHub installs,
live configuration and reloads. Its revision/ETag is independent of the gateway
configuration revision. Provider plugins add their types to the backend editor;
set a backend's provider option `auth_plugin` to use an installed authentication
plugin. The proxy editor also accepts an HTTP authentication plugin ID.
See [plugin installation, API and development](plugins.md).

The console depends on `@sloth-os/mm-gateway-ts` directly from a pinned commit
of `sloth-os/mm-gateway-ts`. The current upstream SDK predates the management
endpoints. `web/src/sdk/management.ts` extends its `MetaApi` and shares the
upstream `Configuration`, Axios instance and bearer credential. It adds the
management operation methods, with contract types generated from
`docs/openapi.json` in `web/src/sdk/schema.d.ts`. Public Prometheus retrieval
uses the upstream SDK's `getMetrics` method. There is no separate fetch client.

The existing `openapi.yml` workflow will generate the management classes into
the upstream TypeScript, Python and Go SDKs when the updated contract is
published. Until then, the local management bindings allow the frontend to
build against the current upstream commit.

To develop against a running local gateway:

```bash
# In the repository root:
MANAGEMENT_API_KEY=your-admin-token mm-gateway

# In another terminal:
cd web
npm ci
npm run dev
```

Open `http://127.0.0.1:5173/admin/`. Vite forwards API requests to port 8000;
set `GATEWAY_URL` on the Vite process to use a different local upstream. The
admin token is held in memory only, cleared on disconnect, and must be entered
again after a reload.

After changing the API contract:

```bash
python scripts/generate_openapi.py
cd web
npm run sdk:generate
npm run build
npx playwright install chromium
npm test
npm run test:production
```

The browser suite starts a local gateway with in-memory providers, exercises
real authenticated SDK traffic and mutations, and verifies desktop/mobile
rendering without vendor calls. Production tests repeat the suite through a
prefix-stripping proxy and check assets, redirects and API docs. The portable
test proxy needs only Node; set `CADDY_TEST_BINARY=/path/to/caddy` to run those
tests through real Caddy using `web/tests/Caddyfile`.
It defaults to `../.venv/bin/python`; set
`GATEWAY_TEST_PYTHON=python` if the test dependencies are installed elsewhere.
CI runs Python tests, checks generated schema freshness, builds the console,
and runs the browser suite against the compiled console before building the Docker image.
