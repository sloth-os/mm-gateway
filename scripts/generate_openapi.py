#!/usr/bin/env python3
"""Generate the mm-gateway OpenAPI (Swagger) spec as a static ``openapi.json``.

The gateway's FastAPI app auto-generates an OpenAPI 3.x schema from its routes
and Pydantic models. This script dumps that schema to a file so it can be
published as static API docs (e.g. via the ``openapi.yml`` GitHub workflow to
GitHub Pages) without running the server.

The schema is *independent of provider configuration*: the routes are registered
unconditionally in ``create_app``, and provider credentials only affect runtime
behaviour (which models ``GET /v1/models`` lists), not the route/response shapes
that make up the spec. So we build the app with an empty ``Settings()`` and no
network or secrets — the resulting ``openapi.json`` is identical to one produced
by a fully-configured gateway.

Usage::

    python scripts/generate_openapi.py [output_path]   # default: docs/openapi.json

Exits non-zero if the app fails to build or the schema is missing the expected
paths, so the publish workflow fails fast rather than shipping a broken spec.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mm_gateway.config import Settings
from mm_gateway.server.app import create_app

# The complete public REST surface. Exact equality prevents compatibility aliases
# or accidental new routes from being published without an explicit API decision.
EXPECTED_PATHS = {
    "/health",
    "/v1/models",
    "/v1/models/limits",
    "/v1/images",
    "/v1/images/{image_id}",
    "/v1/videos",
    "/v1/videos/{video_id}",
    "/v1/music",
    "/v1/music/{music_id}",
    "/v1/audio",
    "/v1/audio/{audio_id}",
    "/v1/audio/estimate",
    "/v1/voices",
    "/v1/voices/{voice_id}",
    "/v1/voices/estimate",
    "/v1/voices/designs",
    "/v1/voices/designs/estimate",
    "/v1/transcriptions",
    "/v1/transcriptions/{transcription_id}",
    "/v1/transcriptions/estimate",
    # Auto mode's cost control (docs/design/auto-mode.md).
    "/v1/images/estimate",
    "/v1/videos/estimate",
    "/v1/music/estimate",
    "/v1/usage",
    "/proxy/{domain}/{path}",
    "/metrics",
    "/v1/management/status",
    "/v1/management/config",
    "/v1/management/backends/{name}",
    "/v1/management/backend-types/{provider_type}/models",
    "/v1/management/backends/discover-models",
    "/v1/management/keys/{key_id}",
    "/v1/management/proxies/{domain}",
    "/v1/management/metrics",
    "/v1/management/tasks",
    "/v1/management/usage",
    "/v1/management/plugins",
    "/v1/management/plugins/install",
    "/v1/management/plugins/{plugin_id}",
    "/v1/management/plugins/{plugin_id}/reload",
    "/v1/management/plugins/{plugin_id}/update",
}


def main(argv: list[str]) -> int:
    out = Path(argv[1]) if len(argv) > 1 else Path("docs/openapi.json")

    # Empty Settings: no backends, no keys. The OpenAPI schema is the same
    # regardless of provider creds (see module docstring), so this avoids any
    # need for secrets or network when generating the spec.
    app = create_app(Settings())
    spec = app.openapi()

    paths = set(spec.get("paths", {}))
    if paths != EXPECTED_PATHS:
        missing = EXPECTED_PATHS - paths
        unexpected = paths - EXPECTED_PATHS
        print(
            "openapi paths differ from the public contract: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}",
            file=sys.stderr,
        )
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"wrote {out} ({out.stat().st_size} bytes, {len(paths)} paths, "
          f"openapi {spec.get('openapi')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
