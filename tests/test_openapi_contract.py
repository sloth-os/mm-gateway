"""Assertions for the published provider-neutral REST contract."""

from __future__ import annotations

from mm_gateway.config import Settings
from mm_gateway.server.app import create_app

EXPECTED_OPERATIONS = {
    ("/health", "get"): "getHealth",
    ("/metrics", "get"): "getMetrics",
    ("/v1/models", "get"): "listModels",
    ("/v1/models/limits", "get"): "listModelLimits",
    ("/v1/images", "post"): "createImage",
    ("/v1/images/{image_id}", "get"): "getImage",
    ("/v1/videos", "post"): "createVideo",
    ("/v1/videos/{video_id}", "get"): "getVideo",
    ("/v1/music", "post"): "createMusic",
    ("/v1/music/{music_id}", "get"): "getMusic",
    ("/v1/audio", "post"): "createAudio",
    ("/v1/audio/{audio_id}", "get"): "getAudio",
    ("/v1/audio/estimate", "post"): "estimateAudio",
    ("/v1/voices", "post"): "createVoice",
    ("/v1/voices", "get"): "listVoices",
    ("/v1/voices/{voice_id}", "get"): "getVoice",
    ("/v1/voices/estimate", "post"): "estimateVoice",
    ("/v1/voices/designs", "post"): "createVoiceDesign",
    ("/v1/voices/designs/estimate", "post"): "estimateVoiceDesign",
    ("/v1/transcriptions", "post"): "createTranscription",
    ("/v1/transcriptions/{transcription_id}", "get"): "getTranscription",
    ("/v1/transcriptions/estimate", "post"): "estimateTranscription",
    # Auto mode's cost control (docs/design/auto-mode.md).
    ("/v1/images/estimate", "post"): "estimateImage",
    ("/v1/videos/estimate", "post"): "estimateVideo",
    ("/v1/music/estimate", "post"): "estimateMusic",
    ("/v1/usage", "get"): "getUsage",
    ("/v1/management/status", "get"): "getManagementStatus",
    ("/v1/management/config", "get"): "getManagementConfig",
    ("/v1/management/config", "put"): "replaceManagementConfig",
    ("/v1/management/backends/{name}", "put"): "putManagementBackend",
    ("/v1/management/backends/{name}", "delete"): "deleteManagementBackend",
    ("/v1/management/backend-types/{provider_type}/models", "get"): "getManagementBuiltinModels",
    ("/v1/management/backends/discover-models", "post"): "discoverManagementBackendModels",
    ("/v1/management/keys/{key_id}", "put"): "putManagementKey",
    ("/v1/management/keys/{key_id}", "delete"): "deleteManagementKey",
    ("/v1/management/proxies/{domain}", "put"): "putManagementProxy",
    ("/v1/management/proxies/{domain}", "delete"): "deleteManagementProxy",
    ("/v1/management/metrics", "get"): "getManagementMetrics",
    ("/v1/management/tasks", "get"): "listManagementTasks",
    ("/v1/management/usage", "get"): "listManagementUsage",
    ("/v1/management/plugins", "get"): "getManagementPluginStore",
    ("/v1/management/plugins/install", "post"): "installManagementGitHubPlugin",
    ("/v1/management/plugins/{plugin_id}", "put"): "putManagementPlugin",
    ("/v1/management/plugins/{plugin_id}", "delete"): "deleteManagementPlugin",
    ("/v1/management/plugins/{plugin_id}/reload", "post"): "reloadManagementPlugin",
    ("/v1/management/plugins/{plugin_id}/update", "post"): "updateManagementGitHubPlugin",
}

# The general pass-through proxy is a separate public surface: one catch-all
# path forwarded verbatim for every HTTP method. It shares the bearer-key
# auth + Problem Details contract but is not part of the media-generation
# operation set above, so it is asserted separately.
PROXY_PATH = "/proxy/{domain}/{path}"
PROXY_METHODS = ["get", "post", "put", "patch", "delete", "head", "options"]


def _spec() -> dict:
    return create_app(Settings()).openapi()


def _walk_schema(value, path=()):
    if isinstance(value, dict):
        yield path, value
        for key, child in value.items():
            yield from _walk_schema(child, (*path, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk_schema(child, (*path, index))


def test_openapi_has_only_the_intended_rest_paths_and_operation_ids():
    spec = _spec()
    expected_paths = {path for path, _ in EXPECTED_OPERATIONS} | {PROXY_PATH}
    assert set(spec["paths"]) == expected_paths
    for (path, method), operation_id in EXPECTED_OPERATIONS.items():
        assert spec["paths"][path][method]["operationId"] == operation_id
    # Every proxy method is present with a unique operationId.
    proxy_ops = spec["paths"][PROXY_PATH]
    assert set(proxy_ops) == set(PROXY_METHODS)
    op_ids = {op["operationId"] for op in proxy_ops.values()}
    assert len(op_ids) == len(PROXY_METHODS)


def test_create_operations_are_202_resources_with_polling_headers():
    spec = _spec()
    for path in ("/v1/images", "/v1/videos", "/v1/music", "/v1/audio", "/v1/voices", "/v1/voices/designs",
                 "/v1/transcriptions"):
        responses = spec["paths"][path]["post"]["responses"]
        assert "200" not in responses
        assert "409" in responses
        assert "application/problem+json" in responses["402"]["content"]
        assert "Retry-After" in responses["429"]["headers"]
        created = responses["202"]
        assert set(created["headers"]) == {
            "ETag",
            "Idempotency-Replayed",
            "Link",
            "Location",
            "Retry-After",
        }
        schema = created["content"]["application/json"]["schema"]
        assert schema["$ref"].startswith("#/components/schemas/")

        parameters = spec["paths"][path]["post"]["parameters"]
        assert any(parameter["name"] == "Idempotency-Key" for parameter in parameters)


def test_get_operations_support_conditional_polling():
    spec = _spec()
    for path in (
        "/v1/images/{image_id}",
        "/v1/videos/{video_id}",
        "/v1/music/{music_id}",
        "/v1/audio/{audio_id}",
        "/v1/voices/{voice_id}",
        "/v1/transcriptions/{transcription_id}",
    ):
        operation = spec["paths"][path]["get"]
        assert "304" in operation["responses"]
        assert "ETag" in operation["responses"]["200"]["headers"]
        assert any(
            parameter["name"] == "If-None-Match"
            for parameter in operation["parameters"]
        )

    models = spec["paths"]["/v1/models"]["get"]
    assert "304" in models["responses"]
    assert "ETag" in models["responses"]["200"]["headers"]
    assert any(
        parameter["name"] == "If-None-Match"
        for parameter in models["parameters"]
    )


def test_validation_errors_use_shared_problem_details():
    spec = _spec()
    for path, method in EXPECTED_OPERATIONS:
        if path in {"/health", "/metrics"}:
            continue
        response = spec["paths"][path][method]["responses"]["422"]
        assert set(response["content"]) == {"application/problem+json"}
        schema = response["content"][
            "application/problem+json"
        ]["schema"]
        assert schema == {"$ref": "#/components/schemas/ProblemDetail"}


def test_proxy_methods_carry_problem_detail_422_and_require_auth():
    # The proxy catch-all forwards every HTTP method through one handler, so
    # each method shares the Problem Details validation contract and the
    # bearer-key auth dependency. Asserting HEAD/OPTIONS too is what locks in
    # the fix: the OpenAPI post-processor must attach the problem+json 422 (and
    # BearerAuth security) to those methods, not leave FastAPI's default 422 that
    # $refs a popped schema — that dangling ref crashed the Go SDK generator.
    spec = _spec()
    for method in PROXY_METHODS:
        op = spec["paths"][PROXY_PATH][method]
        assert op["security"] == [{"BearerAuth": []}]
        response = op["responses"]["422"]
        assert set(response["content"]) == {"application/problem+json"}
        schema = response["content"]["application/problem+json"]["schema"]
        assert schema == {"$ref": "#/components/schemas/ProblemDetail"}


def test_public_parameter_schemas_are_strict_and_provider_neutral():
    schemas = _spec()["components"]["schemas"]
    provider_fields = {
        "n",
        "response_format",
        "output_format",
        "output_compression",
        "generate_audio",
        "camera_fixed",
        "prompt_extend",
        "return_last_frame",
        "motion_bucket_id",
        "cfg_scale",
        "service_tier",
        "audio_quality",
        "is_instrumental",
        "lyrics_optimizer",
        "voice_id",
        "style_weight",
        "weirdness_constraint",
        "audio_weight",
        "size",
        "aspect_ratio",
        "resolution",
    }
    for name in ("ImageParameters", "VideoParameters", "MusicParameters", "AudioParameters", "VoiceParameters"):
        schema = schemas[name]
        assert schema["additionalProperties"] is False
        assert provider_fields.isdisjoint(schema["properties"])


def test_requests_are_strict_but_responses_allow_additive_fields():
    schemas = _spec()["components"]["schemas"]
    for name in (
        "ImageRequest",
        "VideoRequest",
        "MusicRequest",
        "AudioRequest",
        "VoiceCloneRequest",
        "ImageParameters",
        "VideoParameters",
        "MusicParameters",
        "AudioParameters",
        "VoiceParameters",
        "VoiceConsent",
        "VoiceSampleInput",
        "Dimensions",
    ):
        assert schemas[name]["additionalProperties"] is False
    for name in (
        "ImageTaskResponse",
        "VideoTaskResponse",
        "MusicTaskResponse",
        "AudioTaskResponse",
        "VoiceResponse",
        "ProblemDetail",
    ):
        assert schemas[name]["additionalProperties"] is True


def test_inputs_have_one_canonical_non_empty_array_shape():
    schemas = _spec()["components"]["schemas"]
    for name in ("ImageRequest", "VideoRequest", "MusicRequest", "AudioRequest", "VoiceCloneRequest"):
        schema = schemas[name]
        input_schema = schema["properties"]["input"]
        assert input_schema["type"] == "array"
        assert input_schema["minItems"] == 1
        assert "anyOf" not in input_schema
        assert isinstance(schema["example"]["input"], list)


def test_fields_do_not_publish_alternate_non_null_shapes():
    allowed_one_of = {
        ("components", "schemas", name, "properties", "input", "items")
        for name in ("ImageRequest", "VideoRequest", "MusicRequest")
    }
    seen_one_of = set()

    for path, schema in _walk_schema(_spec()):
        if "anyOf" in schema:
            non_null = [
                item for item in schema["anyOf"] if item.get("type") != "null"
            ]
            assert len(non_null) <= 1, ".".join(map(str, path))
        if "oneOf" in schema:
            seen_one_of.add(path)

    assert seen_one_of == allowed_one_of


def test_media_parts_and_outputs_use_one_uri_shape():
    schemas = _spec()["components"]["schemas"]
    inputs = (
        "ImageInput",
        "VideoImageInput",
        "VideoAudioInput",
        "VideoInput",
        "MusicImageInput",
        "MusicAudioInput",
    )
    for name in inputs:
        schema = schemas[name]
        assert "uri" in schema["properties"]
        assert "uri" in schema["required"]
        assert {"url", "data", "mime_type"}.isdisjoint(schema["properties"])

    for name in ("ImageOutput", "VideoOutput", "MusicOutput"):
        schema = schemas[name]
        assert "uri" in schema["properties"]
        assert "uri" in schema["required"]
        assert {"url", "data", "cover_url"}.isdisjoint(schema["properties"])


def test_visual_parameters_use_one_dimensions_shape():
    schemas = _spec()["components"]["schemas"]
    dimensions = schemas["Dimensions"]
    assert dimensions["additionalProperties"] is False
    assert set(dimensions["properties"]) == {"width", "height"}
    assert set(dimensions["required"]) == {"width", "height"}

    legacy = {"size", "width", "height", "aspect_ratio", "resolution"}
    for name in ("ImageParameters", "VideoParameters"):
        properties = schemas[name]["properties"]
        assert "dimensions" in properties
        assert legacy.isdisjoint(properties)


def test_unused_fastapi_validation_envelopes_are_not_published():
    spec = _spec()
    schemas = spec["components"]["schemas"]
    assert "HTTPValidationError" not in schemas
    assert "ValidationError" not in schemas
    # Absent is not enough: the gateway pops these schemas because every public
    # operation returns ProblemDetail for validation errors instead. A response
    # that still $refs a popped schema is a dangling ref — openapi-generator's
    # swagger-parser aborts on it (it broke the Go SDK publish job when the
    # proxy's HEAD/OPTIONS kept FastAPI's default 422). Assert nothing in the
    # published spec points at the removed envelopes.
    popped = {
        "#/components/schemas/HTTPValidationError",
        "#/components/schemas/ValidationError",
    }
    for path, node in _walk_schema(spec):
        if isinstance(node, dict) and node.get("$ref") in popped:
            raise AssertionError(
                f"dangling $ref to a popped schema at "
                f"{'.'.join(map(str, path))}: {node['$ref']}"
            )


def test_every_ref_resolves_to_a_defined_component():
    # openapi-generator's swagger-parser aborts on any $ref whose target is
    # missing (it broke the Go SDK publish job via a dangling HTTPValidationError
    # ref). Walk the whole spec and assert every internal component ref resolves,
    # so a future dangling ref fails this local gate instead of a downstream job.
    spec = _spec()
    components = spec.get("components", {})
    buckets = {
        name: components.get(name, {})
        for name in (
            "schemas",
            "responses",
            "parameters",
            "examples",
            "requestBodies",
            "headers",
            "securitySchemes",
            "links",
            "callbacks",
        )
    }
    dangling = []
    for path, node in _walk_schema(spec):
        if not (isinstance(node, dict) and "$ref" in node):
            continue
        ref = node["$ref"]
        if not ref.startswith("#/components/"):
            continue  # this spec uses only internal component refs
        kind, _, name = ref[len("#/components/"):].partition("/")
        if name not in buckets.get(kind, {}):
            dangling.append((ref, ".".join(map(str, path))))
    assert not dangling, (
        f"dangling $refs (would break openapi-generator): {dangling}"
    )


def test_model_catalogue_does_not_expose_backend_details():
    properties = _spec()["components"]["schemas"]["ModelEntry"]["properties"]
    assert set(properties) == {"id", "object", "modality"}


def test_routing_and_errors_do_not_expose_backend_identity():
    schemas = _spec()["components"]["schemas"]
    routing = schemas["RoutingDirective"]
    # Auto mode's policy members (docs/design/auto-mode.md); none names a backend.
    assert set(routing["properties"]) == {"profile", "optimize", "max_cost_usd", "fallback", "budget"}
    assert routing["required"] == []  # every member is optional
    assert set(schemas["BudgetDirective"]["properties"]) == {"scope", "limit_usd"}
    # What a task or an estimate reports about routing stays provider-neutral too.
    for name in ("RoutingInfo", "EstimateCandidate", "EstimateResponse", "BudgetState"):
        assert not {"provider", "backend", "account"} & set(schemas[name]["properties"]), name
    problem_properties = schemas["ProblemDetail"]["properties"]
    assert "provider" not in problem_properties
    assert {
        "type",
        "title",
        "status",
        "detail",
        "instance",
        "code",
        "request_id",
        "errors",
    } == set(problem_properties)


def test_duration_units_are_explicit_in_public_parameters():
    schemas = _spec()["components"]["schemas"]
    for name in ("VideoParameters", "MusicParameters"):
        properties = schemas[name]["properties"]
        assert "duration_seconds" in properties
        assert "duration" not in properties


def test_video_operation_is_one_neutral_enum_and_input_seconds_are_reported():
    schemas = _spec()["components"]["schemas"]
    operation = schemas["VideoParameters"]["properties"]["operation"]
    values = [v for alt in operation.get("anyOf", [operation]) for v in alt.get("enum", [])]
    assert values == ["generate", "edit", "extend"]
    assert "input_duration_seconds" in schemas["Usage"]["properties"]
