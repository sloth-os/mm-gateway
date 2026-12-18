# Provider API reference

Concrete, code-verified facts for each provider SDK installed in this repo's
venv. This is the source of truth the gateway adapters were written against.
Models/params marked *(docs)* are from official docs, not the installed SDK.

Everything below is adapter-side implementation detail. These native field
names are not accepted by the public REST or MCP parameter schemas; see
`docs/design/unification.md` for the provider-neutral contract.

Every adapter routes its outbound SDK/httpx traffic through the configured
`outbound_proxy` (HTTP or SOCKS5): a global default, overridable per backend via
`outbound_proxy` / `extra["outbound_proxy"]`, resolved at startup. HTTP proxies
need no extra dep on the httpx paths; SOCKS5 needs the optional `[socks]` extra
(`socksio` for httpx-based providers), and the dashscope (aiohttp) path routes
any explicit proxy — HTTP or SOCKS — through `aiohttp-socks`. See the README
*Outbound proxy* section.

---

## Transcription adapters (speech-to-text)

Every transcription adapter (`mm_gateway/providers/_transcription_*.py`) accepts a task at once and runs one upstream
transcription in the background monitor (`TranscriptionTaskMixin`); queued upstream jobs (Model Studio, Doubao
Speech) are polled until they end. Plain `httpx` through the gateway's client (outbound proxy, request log) except
Fish Audio (its SDK) and Vertex AI (google-genai). Recordings are read with the voice-sample downloader's protections
(public addresses only, pinned IP, no provider credentials, bounded size) when a provider takes no URL. See
[the transcription design](../design/transcription.md) for the models, limits and prices.

- **openai**: `POST {base}/audio/transcriptions` multipart (`file` named `recording.<ext>`, `model`, `language` or
  `languages[]` for `gpt-transcribe` (`zh-tw`/`zh-cn`/`zh-hk`), `prompt`, `keywords[]`, `response_format`
  `json` / `verbose_json` + `timestamp_granularities[]` (whisper-1) / `diarized_json` + `chunking_strategy=auto`
  (diarize model)). Usage `{type: duration, seconds}` or `{type: tokens, ...}`.
- **xai**: `POST {host}/v1/stt` multipart: `model`, `language`, `diarize`, repeated `keyterm`, then `file` (last) or
  `url`. Response `text`, `language`, `duration`, `words[{text,start,end,speaker}]`.
- **openrouter**: `POST {base}/audio/transcriptions` JSON: `model` (`author/slug`), `input_audio{data, format}`,
  `language` (ISO 639-1), `prompt`, `response_format`, `timestamp_granularities`, `diarize`, `keyterms`. `usage.cost`
  becomes the task's provider-reported cost.
- **elevenlabs**: `POST {base}/v1/speech-to-text` multipart (`xi-api-key`): `model_id`, `file` or `source_url`,
  `language_code`, `diarize`, `num_speakers`, repeated `keyterms`, `tag_audio_events=false`, `timestamps_granularity`
  `none`/`word`. Words of type `word` only; `exp(logprob)` is the confidence.
- **fish**: SDK `asr.transcribe(audio, model, language, include_timestamps, tag_audio_events=False, diarize,
  max_speakers, keyterms, request_options={"timeout": 900})` → MessagePack `POST /v1/asr` with the `model` header.
  Pro models: `segments` are words, `speaker_turns` the segments; `<|speaker:N|>` markers stripped from `text`.
- **minimax**: `POST {host}/v1/speech_to_text` multipart (`model`, `file`, `response_format` `json` /
  `verbose_json`, `timestamp_level=word`), optional `language` header (`yue` for zh-HK, `fil` for tl).
- **google**: `POST {host}/v1beta/models/{model}:generateContent` (`x-goog-api-key`): one `inlineData` part (≤20 MB)
  or `fileData` from a resumable Files API upload (`/upload/v1beta/files`, deleted after), and
  `generationConfig.audioTranscriptionConfig{languageCodes, customVocabulary, wordTimestamp, diarization}`. Parts
  `audioTranscription{text, speakerLabel, languageCode, words[{word, startOffset, endOffset}]}`.
- **vertex**: `client.aio.models.generate_content(model, contents=[Part.from_bytes(audio), Part.from_text(
  instructions)], config=GenerateContentConfig(temperature=0, response_mime_type="application/json",
  response_schema=..., audio_timestamp=...))` on a lazily built 15-minute client.
- **azure**: `POST https://{region}.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=
  2025-10-15` (or the resource's HTTPS endpoint), `Ocp-Apim-Subscription-Key`, multipart `audio` + `definition`
  (`locales`, `diarization{enabled, maxSpeakers}`, `phraseList{phrases}`, `profanityFilterMode: None`, `audioUrl`,
  `enhancedMode{enabled, task, prompt}` for LLM Speech or `{enabled, model: MAI-Transcribe-*, modelOptions}`).
- **dashscope**: short: `POST {base}/services/aigc/multimodal-generation/generation` with `X-DashScope-SSE: enable`
  (`input_audio.data` data URI, `input_text` context messages, `parameters{format, language_hints, vocabulary,
  speaker_diarization_enabled}`; Qwen3-ASR: `content[{audio}]` + `asr_options`), finished sentences collected from
  the stream. Long: `POST {base}/services/audio/asr/transcription` (`X-DashScope-Async: enable`, `file_urls`,
  `parameters{channel_id, language_hints, diarization_enabled, speaker_count, vocabulary}`) → `GET {base}/tasks/{id}`
  → the `transcription_url` result file (read without the key). Inline recordings: `GET {base}/uploads?action=
  getPolicy`, a form POST to `upload_host`, then `oss://` with `X-DashScope-OssResourceResolve: enable`.
- **volcengine**: Doubao Speech `POST {openspeech}/api/v3/auc/bigmodel/submit` then `/query` (same
  `X-Api-Request-Id`), or `/recognize/flash`; headers `X-Api-Key` (or `X-Api-App-Key` + `X-Api-Access-Key`),
  `X-Api-Resource-Id` (the model id), `X-Api-Sequence: -1`; status in `X-Api-Status-Code` (20000000 done, 20000001/2
  waiting, 20000003 silence). Ark: `POST {ark}/chat/completions` with an `input_audio{data, format}` part and the
  JSON-transcript instructions.

---

## openai — `openai` v2.53.0

- **Speech and custom voices** use a separate authenticated REST transport:
  `/v1/audio/speech`, `/v1/audio/voice_consents`, and `/v1/audio/voices`. Binary
  speech becomes a normalized audio output; custom voices upload consent before
  the speaker sample. Cloning requires operator opt-in and eligible upstream
  access. See [speech research and mappings](../design/audio.md).

- **Client**: `from openai import AsyncOpenAI; AsyncOpenAI(api_key=, base_url=)` (env `OPENAI_API_KEY`, `OPENAI_BASE_URL`).
- **Sync vs async URL**: two `AsyncOpenAI` instances — image (DALL·E/GPT-Image)
  on `base_url` (the `OPENAI_IMAGE_BASE_URL` sync endpoint) and video (Sora) on
  `backend.extra["video_base_url"]` (the `OPENAI_VIDEO_BASE_URL` async
  endpoint, set by `config.py` when it differs from the image one). For the
  real api.openai.com both share one host, so the two clients collapse to the
  same base (or `None`, the SDK default) unless an operator pins them apart.
- **Image**: `client.images.generate(model, prompt, n, size, quality, response_format, style, background, output_format, user, ...)`.
  - Models: `gpt-image-2.5-sunburst`, `gpt-image-2.5-flare` (2026-09-08 snapshots), `gpt-image-2`; `gpt-image-1`
    (shut down 2026-10-23), `gpt-image-1-mini` (shuts down 2026-12-01), `dall-e-2`/`dall-e-3` (shut down 2026-05-12)
    stay in the catalogue as retired or deprecated
    ([deprecations](https://developers.openai.com/api/docs/deprecations)).
  - GPT-image models **always** return `data[].b64_json`; `dall-e-2/3` return `data[].url` (default) or `b64_json`.
  - `response.data[i].b64_json | .url`; `usage` only for gpt-image.
- **Edit**: `client.images.edit(image=<file>, mask=, model, prompt, ...)` — multipart. The gateway uses it for any image request with input images (uploaded as files, a URL fetched through the outbound proxy).
- **Video (Sora)**: `client.videos.create(model, prompt, seconds="4|8|12", size, input_reference=<file>)` → `Video{id,status,progress}`. Poll `client.videos.retrieve(id)` until `completed`/`failed`, then `client.videos.download_content(id)` → MP4 bytes.
  - Models: `sora-2`, `sora-2-pro` — the Videos API was removed on 2026-09-24 (retired in the catalogue).

## google-genai — `google-genai` v2.19.0

- **Speech and voice design** (Gemini 3.8 TTS: `gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`; alias
  `gateway-audio-gemini`) use the speech REST transport with `x-goog-api-key`: `POST /v1beta/interactions` with the
  transcript as a `user_input` text block, `instructions` as its `speech_metadata` style, `response_format`
  (`audio/wav`, or `audio/l16` for PCM, at 8/16/24 kHz) and `generation_config.speech_config` (`voice`, `language`);
  the last `steps[].content[]` audio block becomes an inline WAV or PCM output. Voice design is
  `POST /v1beta/voices` (`store: true`, a `prompted` voice with `display_name`, `prompted.input` and optional
  `language_code`); the stored `voice_...` id and WAV `sample_audio` become the voice and its preview. Env
  `GOOGLE_AUDIO_*` (or `GOOGLE_TTS_*`). See [speech research and mappings](../design/audio.md).
- **Client**: `from google import genai; client = genai.Client(api_key=)` (env `GOOGLE_API_KEY`/`GEMINI_API_KEY`). Async via `client.aio.models.*`.
- **Sync vs async URL**: two `genai.Client` instances — image (Imagen /
  generate_content) on `base_url` (the `GOOGLE_IMAGE_BASE_URL` sync endpoint)
  and video (Veo) on `backend.extra["video_base_url"]` (the
  `GOOGLE_VIDEO_BASE_URL` async endpoint, set by `config.py` when it differs
  from the image one). For the real generativelanguage.googleapis.com both
  share one host, so the two clients collapse unless an operator pins them
  apart. Music (Lyria) stays on its own REST base `_music_base`
  (`music_base_url` → `base_url` → SDK default), independent of both.
- **Image (Imagen)**: `client.aio.models.generate_images(model, prompt, config=GenerateImagesConfig(...))`.
  - Models: `imagen-4.0-generate-001` (shut down on the Gemini API on 2026-08-17), `imagen-3.0-generate-001`
    (Vertex, retired 2026-06-30).
  - Response: `resp.generated_images[i].image.image_bytes` (bytes; **no URL** on dev API).
- **Image (Gemini native)**: `generate_content(model=, contents=[prompt, *images], config=GenerateContentConfig(response_modalities=["IMAGE"], image_config=ImageConfig(aspect_ratio=, image_size=)))`. Input images ride as `Part.from_bytes` (base64 / data URLs) or `Part.from_uri`; `image_size` is the request's `resolution` upper-cased (`1K`/`2K`/`4K`). Image bytes in `part.inline_data.data`.
  - Models: `gemini-nano-banana-2.1` (up to 14 references, 1K/2K/4K), `gemini-3-pro-image`, `gemini-3.1-flash-image`
    (deprecated 2026-10-06), `gemini-3.1-flash-lite-image` (1K), `gemini-2.5-flash-image` (shuts down 2027-03-15).
- **Video (Veo)**: `client.aio.models.generate_videos(model, source=GenerateVideosSource(prompt=|image=), config=GenerateVideosConfig(last_frame=, reference_images=[VideoGenerationReferenceImage(reference_type="ASSET")], ...))` → long-running op. Images are `types.Image(image_bytes=|gcs_uri=)`: data URLs are decoded, `gs://` passes through and http(s) images are fetched through the outbound proxy. Poll `client.aio.operations.get(GenerateVideosOperation(name=))` until `op.done`. Result: `op.result.generated_videos[0].video.uri`; fetch bytes via `client.aio.files.download(file=video)`.
  - Models: `veo-2.0-generate-001`, `veo-3.0-generate-001` (shut down 2026-06-30), `veo-3.1-generate-preview`
    (left the Gemini API on 2026-10-22; replacement `gemini-omni-1.1-flash`).
- **Video (Gemini Omni Flash)**: the Interactions API, not `generate_videos`
  ([guide](https://ai.google.dev/gemini-api/docs/omni)). `POST /v1beta/interactions` with
  `{model, input: [text, image..., video...], response_format: {type: "video", aspect_ratio, resolution, duration},
  background: true, store: true, generation_config: {video_config: {task}}}` over httpx (`x-goog-api-key`) on the video
  host; the gateway task id is `interactions/{id}` and the poll `GET`s `/v1beta/interactions/{id}`. A completed
  interaction carries the MP4 inline (`steps[].content[]` `{type: "video", data}`), returned as a `data:` URL.
  - Inputs, in source order: first frame, last frame, reference images, videos (`task` `image_to_video` with frames,
    `reference_to_video` with references only). Audio parts are dropped (unsupported); `negative_prompt` is [merged into the prompt](../design/unification.md#best-effort).
  - `aspect_ratio` `16:9`/`9:16`; `resolution` `360p`/`720p`/`1080p`/`4k` (nearest to the short side); `duration`
    clamped to 3–10 s and sent as `"Ns"`.
  - Models: `gemini-omni-1.1-flash`.
- **Music (Lyria 3)**: REST `POST {music_base}/v1beta/interactions` over a per-request `httpx.AsyncClient(timeout=240.0)` — the Interactions surface. Auth = api_key in the `x-goog-api-key` header (matching the google-genai SDK). `music_base` = `backend.extra["music_base_url"]` or `backend.base_url` or `https://generativelanguage.googleapis.com`.
  - Models: `lyria-3.5` (default), `lyria-3-pro-preview` (previous generation), `lyria-3-clip-preview` (30 s clips).
  - Body: `{model, input: parts[], response_format?, generation_config?}` (top-level fields; there is no `config` wrapper on this surface). Canonical text, image, and audio parts become native input parts. Data URLs are decoded into inline `{type, mime_type, data}` blocks; ordinary references remain URL blocks. `response_format={"type":"audio","mime_type":...}` selects the container when `audio_format` is set. `generation_config` carries `seed` plus the translated negative prompt, guidance, and output count (best-effort).
  - Synchronous — a single call returns audio inline. Wrapped as a synthetic in-memory task (id `lyria-{uuid4.hex}`) that moves `pending -> running -> succeeded` on the first poll, like ElevenLabs/MiniMax.
  - Response: `steps[].content[]` (or `model_output[].content[]`) blocks — `{type:"audio", data}` (base64) and `{type:"text", text}` (lyrics); top-level `output_audio`/`audio` and `output_text`/`text` fallbacks. `audio_media_type` derived from the requested format (`audio/wav` / `audio/mpeg` / `audio/{format}`), defaulting to `audio/wav`. `usage = MusicUsage(duration=int(request.duration))` when duration set.
  - Errors: `httpx.HTTPError` or HTTP ≥400 → `ProviderRequestError(502)`; no audio → `TaskFailedError`; unknown task id → 404.

## vertex — `google-genai` v2.19.0 (Vertex mode)

Vertex AI is the Gemini Enterprise Agent Platform surface: it exposes the
**same** Imagen/Veo/Lyria models as the AI Studio (google) adapter above,
reached through the **same** `google-genai` SDK, only the client is built with
`vertexai=True`. So this adapter reuses the google adapter's Imagen/Veo
request/response logic (`GenaiImageVideoMixin`) and the shared Lyria helpers
(`mm_gateway.providers._lyria`) verbatim; only `genai.Client` construction
differs.

- **Auth: Application Default Credentials only (no API key).** A
  service-account JSON key is resolved in this order:
  - `backend.extra["credentials_json"]` — raw JSON content (env
    `VERTEX_CREDENTIALS_JSON`, used by CI where a GitHub secret holds the file
    contents verbatim). Loaded with `google.auth.load_credentials_from_dict`.
  - `backend.extra["credentials_file"]` — filesystem path to a key JSON (env
    `VERTEX_CREDENTIALS_FILE`, used by YAML deployments). Loaded with
    `google.auth.load_credentials_from_file`.
  - Else ambient ADC — `google.auth.default(scopes=[cloud-platform])` — so a
    host that has run `gcloud auth application-default login` or runs on
    GCE/GKE/Workload Identity (or sets `GOOGLE_APPLICATION_CREDENTIALS`) works
    with no explicit key.
  - The resolved `Credentials` are passed straight to
    `genai.Client(credentials=...)`. **`api_key` is never set.** No key and no
    ambient ADC raises `ProviderNotConfiguredError("vertex")`.
- **Client**: `from google import genai; genai.Client(vertexai=True,
  credentials=, project=, location=, http_options=types.HttpOptions(...))`.
  Three instances — image (Imagen/generate_content) on `base_url` (an operator
  `VERTEX_*_BASE_URL` pin, usually unset), video (Veo) on
  `backend.extra["video_base_url"]` when it differs, and music (Lyria
  Interactions) on `backend.extra["music_base_url"]` when it differs. With
  none pinned the SDK derives the regional endpoint
  `https://{location}-aiplatform.googleapis.com` from the location.
  - `project` = `VERTEX_PROJECT` (env, in `extra["project"]`) or the SA key's
    own `project_id`.
  - `location` = `VERTEX_LOCATION` (env, in `extra["location"]`) —
    **optional**. When unset the provider defaults to `"global"`, which
    selects the `https://aiplatform.googleapis.com` endpoint (no region
    prefix). The global endpoint is the one **Lyria 3 requires** on Vertex —
    Lyria 3 only serves from the global location (regional requests return an
    internal error, see google-genai issue #2533), so defaulting to `global`
    makes the music modality work out of the box; the image/video models accept
    the global endpoint too. An operator who prefers a region (e.g.
    `us-central1`) can still pin it.
  - The injected `httpxAsyncClient` carries the backend-logging event hooks
    (curl format + masked sensitive headers), matching the google adapter.
- **Image (Imagen)** & **Video (Veo)**: identical to the google adapter
  above — `client.aio.models.generate_images(...)` /
  `client.aio.models.generate_videos(...)` + operation poll.
  - Image models: `gemini-nano-banana-2.1`, `gemini-3-pro-image`, `gemini-3.1-flash-image`,
    `gemini-3.1-flash-lite-image`, `gemini-2.5-flash-image`; Imagen (`imagen-4.0-generate-001`,
    `imagen-3.0-generate-001`) retired on Vertex on 2026-06-30.
  - Video models: `veo-3.1-generate-001`, `veo-3.1-fast-generate-001` (GA; retirement 2026-11-17 or later),
    `veo-3.1-lite-generate-001` (preview); Veo 2.0/3.0 retired on 2026-06-30
    ([model versions](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions)).
  - `gemini-omni-1.1-flash-preview` (global) goes through the SDK's `client.aio.interactions.create(**omni_body)` and
    `client.aio.interactions.get(id, stream=False)` — the same background interaction as the AI Studio adapter.
- **Music (Lyria 3)**: the SDK's Interactions surface
  (`client.aio.interactions.create(...)` → REST `POST /v1beta/interactions`),
  the same wire shape the google adapter uses, authenticated with the ADC
  bearer token the SDK injects (not `x-goog-api-key`). Synchronous — a single
  call returns the audio inline — so, like the google adapter, it is wrapped
  as a synthetic in-memory task (id `lyria-{uuid4.hex}`) that moves
  `pending -> running -> succeeded` on the first poll. The body is built by
  `lyria_body()` and the output extracted by `extract_lyria_output()` (both
  accept either the raw JSON dict or the pydantic `Interaction` model).
  - Models: `lyria-3-pro-preview` (up to 184 s; default), `lyria-3-clip-preview` (30 s). Alias `gateway-music-vertex`.
  - Default audio output is MP3; `audio_format` `mp3`/`wav`/`ogg_opus` map to
    `audio/mpeg`/`audio/wav`/`audio/ogg` (the gateway convention every other
    music provider follows).

## xai-sdk — `xai_sdk` v1.17.0 (gRPC)

- **Client**: `from xai_sdk import AsyncClient` (env `XAI_API_KEY`).
- **Adapter note**: the adapter no longer imports `xai_sdk`; it speaks the xAI
  REST API (`POST /v1/images/generations`, `POST /v1/videos/generations` +
  `GET /v1/videos/{id}`) over httpx, so an operator can point the gateway at any
  xAI-compatible HTTP endpoint (`XAI_BASE_URL`) — the same 1:1 env contract every
  other REST adapter honours.
- **Sync vs async URL**: two `httpx` clients — image (Grok Imagine image) on
  `base_url` (the `XAI_IMAGE_BASE_URL` sync endpoint) and video (Grok Imagine
  video) on `backend.extra["video_base_url"]` (the `XAI_VIDEO_BASE_URL` async
  endpoint, set by `config.py` when it differs from the image one). For the real
  api.x.ai both share one host, so the two clients collapse unless an operator
  pins them apart.
- **Image**: `await client.image.sample(prompt, model, image_format="url|base64", aspect_ratio, resolution)` → `.url` / `.base64` / `.image` (bytes).
  - Models: `grok-imagine-image-2.0` (recommended; 1k/2k, quality low/medium, 21:9 and 5:2), `grok-imagine-image`,
    `grok-imagine-image-quality` (retires 2026-11-02, then served by 2.0 at low quality), `grok-imagine-image-pro`
    (retired 2026-05-15). Legacy `grok-2-image-1212` via REST `POST https://api.x.ai/v1/images/generations` only.
- **Video**: `client.video.start(prompt, model, ...)` → `request_id`; poll `client.video.get(request_id)` until `DONE`. Models: `grok-imagine-video-1.5` (alias `-preview`; 1080p t2v/i2v, 14 reference images), `grok-imagine-video-1.5-lite`, `grok-imagine-video` (720p, 7 reference images). Result `.url` (24h TTL). Params: `duration` (1–15 s), `aspect_ratio`, `resolution`, `image` (i2v), `reference_images`, `generate_audio` (from `include_audio`; `false` renders silent video).

## volcengine-ark — `volcenginesdkarkruntime` (env `ARK_API_KEY`)

- **Client**: `from volcenginesdkarkruntime import AsyncArk; AsyncArk(api_key=, base_url=)`; base default `https://ark.cn-beijing.volces.com/api/v3`.
- **Image** (Seedream, OpenAI-compat): the SDK's `client.images.generate(model, prompt, image=, size=, response_format=, seed=, guidance_scale=, watermark=, optimize_prompt_options=, sequential_image_generation=, sequential_image_generation_options=, tools=, output_format=, layer_decomposition=, stream=, extra_body=, ...)` sends every argument it has, the unset ones as JSON `null`, so the adapter posts the body itself (`client.post("/images/generations", body=, cast_to=ImagesResponse)`) with only what is set: `model`, `prompt`, `size`, `response_format`, `watermark`, `output_format`, the input images (`image`: URLs and `data:` URIs; inline parts go as `data:` URIs) and `extra`, whose `extra_body` (`background`, `layer_decomposition_options`) is merged into the body as the SDK would; `extra_headers`, `extra_query` and `timeout` stay request options, `stream` is never sent and no field is ever `null`. It sends no `seed` or `guidance_scale`: only Seedream 3.0 (offline) took them, and Seedream 5.x documents neither, nor group generation, web search or streaming. Models ([model list](https://docs.volcengine.com/docs/82379/1330310), [image API](https://docs.volcengine.com/docs/82379/1541523)):
  - `doubao-seedream-5-5-261028`: multi-turn editing; up to 10 references; one image; 1K/1.5K/2K or WxH up to 8,294,400 px (3840x2160 at 16:9); native RGBA from text or references; layers: 1 base image + up to 99, with rich-text OCR. Built-in price (BytePlus's list price for the same version, `dola-seedream-5-5-261028`, [model pricing](https://docs.byteplus.com/en/docs/modelark/model-pricing), checked 2026-12-11): $0.008 an input image, and an output image by its pixels: $0.020 up to 1536² × 1.05² (2,601,123), $0.035 up to 2048² × 1.05² (4,624,220), $0.079 up to 2880² (8,294,400). The ctaigw aggregator serves it as `doubao-seedream-5.5`, a catalogue entry with the same limits and price.
  - `doubao-seedream-5-0-pro-260628`, `doubao-seedream-5-0-flash-260915`: up to 10 references; one image; 1K/1.5K/2K or WxH up to 4,624,220 px; layers: 1 base image + up to 16. Flash has a built-in price, $0.018 an image (input images free); Pro's first input image is free and each further one $0.003, which the price fields cannot say, so it has none.
  - `doubao-seedream-4-0-260415` (also served as `doubao-seedream-4-0-20260415`): up to 14 references; group output (references + images ≤ 15); 1K/2K/4K; JPEG only.
  - Offline: `doubao-seedream-4-0-250828` (since 2026-11-24) and `doubao-seedream-3-0-t2i-250415` (since 2026-05-11).

  Response `data[].url|b64_json`. Lifecycle: the [model deprecation notice](https://docs.volcengine.com/docs/82379/1350667).
- **Video (Seedance 2.x; 1.0 is offline)** — the typed `content_generation.tasks` resource (a wrapper around the same REST API used to require raw httpx):
  - **Create**: `await client.content_generation.tasks.create(*, model, content, safety_identifier=, callback_url=, return_last_frame=, service_tier=, execution_expires_after=, priority=, generate_audio=, draft=, camera_fixed=, watermark=, seed=, resolution=, ratio=, duration=, frames=, tools=, output_format=, omni_reference_task_type=)` → `ContentGenerationTaskID{id, safety_identifier}`. POSTs `/contents/generations/tasks`.
    - `content` is a list of typed parts (the parts — not the model id — choose t2v / i2v / r2v):
      - `{type:"text", text}` — the prompt (required for t2v).
      - `{type:"image_url", image_url:{url}, role}` — `role` ∈ `first_frame` | `last_frame` | `reference_image`.
      - `{type:"video_url", video_url:{url}, role}` — Seedance 2.x reference video (`role:"reference_video"`).
      - `{type:"audio_url", audio_url:{url}, role}` — Seedance 2.x reference audio (`role:"reference_audio"`).
      - `{type:"draft_task", draft_task:{id}}` — resume a draft task (Seedance 2.5 only).
    - 2.x models ([video API](https://docs.volcengine.com/docs/82379/1520757), [Seedance 2.5 guide](https://docs.volcengine.com/docs/82379/2607688)):
      - `doubao-seedance-2-5-260628`: 4–30 s; 480p–4k; 30 images, 10 videos, 10 audio clips; draft mode.
      - `doubao-seedance-2-5-flash-261115`: 4–30 s; 480p/720p; 10 images, 5 videos, 5 audio clips; no draft.
      - `doubao-seedance-2-0-260128`: 4–15 s; up to 4k.
      - `doubao-seedance-2-0-fast-260128`, `doubao-seedance-2-0-mini-260615`: 4–15 s; 480p/720p.
      - Every 2.0 tier takes 9 images, 3 videos and 3 audio clips.

      First frame, first+last frame and multimodal references are exclusive modes, so a 2.x request with a frame keeps it and drops its references (logged as `volcengine_seedance_references_dropped_for_frames`). A Seedance 2.5 frame task takes only `ratio="adaptive"`, so the adapter sends no ratio with a frame (logged as `volcengine_seedance_ratio_left_to_first_frame`). Width and height pick the resolution tier nearest their area (`960x960` is 720p, `3840x2160` is `4k`), and a `resolution` of `2160p` is sent as `4k`. `seed`, `camera_fixed` and `frames` are Seedance 1.0 parameters: 2.x requests go without them (best effort puts a fixed camera into the prompt, turns frames into seconds and reports a seed as dropped). Typical 2.0 params: `generate_audio=True, ratio="16:9", duration=11, watermark=True`.
    - 1.0: `doubao-seedance-1-0-pro-250528` (silent, 2–12 s; offline since 2026-11-24), `doubao-seedance-1-0-lite-i2v-250428`
      (offline since 2026-05-11).
  - **Poll**: `await client.content_generation.tasks.get(*, task_id)` → `ContentGenerationTask`. GETs `/contents/generations/tasks/{task_id}`.
    - Fields: `id, model, safety_identifier, status, error, content, usage, created_at, updated_at, generate_audio, duration, ratio, resolution, seed, revised_prompt, service_tier, draft, draft_task_id, tools, frames, framespersecond, subdivisionlevel, fileformat, priority, execution_expires_after`.
    - `status` ∈ `running | failed | queued | succeeded | cancelled`.
    - `content` (`Content`): `video_url`, `last_frame_url`, `file_url`.
    - `error` (`ContentGenerationError`): `message`, `code`.
    - `usage` (`Usage`): `completion_tokens`, `total_tokens`.
  - `tasks` also exposes `.list(page_num=, page_size=, status=, task_ids=, model=, service_tier=)` and `.delete(task_id=)`; there is **no** `.cancel`.
- **Sync vs async URL**: two `AsyncArk` clients — image (Seedream) on
  `base_url` (the `*_IMAGE_BASE_URL` sync endpoint) and video (Seedance) on
  `backend.extra["video_base_url"]` (the `*_VIDEO_BASE_URL` async endpoint,
  set by `config.py` when it differs from the image one). For the real Ark
  API both share one host, so the two clients collapse to the same base
  unless an operator pins them apart.

## runapi-flux-2 — `runapi.flux_2.Flux2Client` v0.3.1 (sync)

- **Client**: `Flux2Client(api_key=)` (env `RUNAPI_API_KEY`). **Sync SDK** — wrapped via `asyncio.to_thread` in the adapter.
- **Text-to-image**: `client.text_to_image.create(model, prompt, aspect_ratio, output_resolution)` → `{id}`; poll `client.text_to_image.get(id)` until `completed`; result `images[].url` (temporary).
  - Models: `flux-2-flex-text-to-image`, `flux-2-max-text-to-image`, `flux-2-pro-text-to-image`.
- **Remix (i2i)**: `client.remix_image.create(model, prompt, source_image_urls=[...])`. Models: `flux-2-*-remix-image`.
- **No video.**

## openrouter — `openrouter` v1.1.30

- **Client**: `OpenRouter(api_key=, server_url=)` (env `OPENROUTER_API_KEY`). Headers `HTTP-Referer`, `X-OpenRouter-Title`.
- **Unified image API**: `POST /api/v1/images` body `{model, prompt, aspect_ratio, n, output_format, quality, resolution, size, seed, background, input_references:[{type:"image_url",image_url:{url}}], provider:{only,options}}` → `{created, data:[{b64_json, media_type}], usage}` (always base64).
- **Unified video API**: `POST /api/v1/videos` body `{model, prompt, aspect_ratio, resolution, size, duration, generate_audio, seed, frame_images:[{type:"image_url",image_url:{url},frame_type}], input_references, callback_url}` → `{id, polling_url, status:"pending|in_progress|completed|failed|cancelled|expired", unsigned_urls:[...], usage}`. Poll `GET /api/v1/videos/{id}`; download `GET /api/v1/videos/{id}/content`.
- **Sync vs async URL**: two `httpx` clients — image on `base_url` (the
  `OPENROUTER_IMAGE_BASE_URL` sync endpoint) and video on
  `backend.extra["video_base_url"]` (the `OPENROUTER_VIDEO_BASE_URL` async
  endpoint, set by `config.py` when it differs from the image one). For the
  real openrouter.ai both share one host, so the two clients collapse unless an
  operator pins them apart.

## dashscope — `dashscope` v1.26.5 (env `DASHSCOPE_API_KEY`)

- **Speech and voice design** (Qwen-Audio-TTS 3.1/3.0 plus and flash, CosyVoice 3.5/3 plus and flash; alias
  `gateway-audio-qwen`) use the speech REST transport on the backend's `.../api/v1` endpoint (a bare host gets
  `/api/v1`): `POST services/audio/tts/SpeechSynthesizer` with `model` and every control in `input` (`text`, `voice`,
  `format`, `sample_rate`, `bit_rate` for Opus, `rate`, `seed`, one `language_hints` code, `instruction`). The answer
  is a 24-hour audio URL: remote delivery returns it, inline delivery downloads it without credentials. The
  built-in `default` preset is a Qwen-Audio-TTS 3.1 voice (`longanhuan_v3.1`); other models need a designed voice
  or an operator preset. Voice design is `POST services/audio/tts/customization` (`model: voice-enrollment`,
  `action: create_voice`, `target_model`, `voice_prompt`, `preview_text`, `prefix: gateway`); the voice is bound
  to its target model, so speech with it routes only there. Env `DASHSCOPE_AUDIO_*` (or `DASHSCOPE_TTS_*`). See
  [speech research and mappings](../design/audio.md).

- **Image (Wanx/Qwen-Image)**: native async task path first —
  `AioImageSynthesis.async_call(model, prompt, n, size="W*H", seed, negative_prompt)` →
  task, then `AioImageSynthesis.wait(task_id)` blocks until
  `{output:{task_status:"SUCCEEDED", results:[{url}]}}`. This is the
  unrestricted route serving every model incl. `qwen-image-2.0-pro`. Falls
  back to `AioImageSynthesis.sync_call(...)` (the headerless inline path via
  `BaseAioApi.call`, no `X-DashScope-Async: enable`) when the backend rejects
  async task submission (403 / `AccessDenied` / "does not support asynchronous
  calls"); the gateway wraps both as a synthetic in-memory task.
  - Models: `wanx2.1-t2i-turbo`, `wanx2.1-t2i-plus`, `wan2.2-t2i-flash`, `wan2.2-t2i-plus`, `wan2.5-t2i-preview`
    (the legacy T2I protocol), `qwen-image-3.0-pro`, `qwen-image-3.0`, `qwen-image-2.0-pro`, `qwen-image-2.0`.
  - The messages-shaped generation surface (`AioImageGeneration`) serves `wan*-image*` (`wan2.7-image-pro`,
    `wan2.7-image`, `wan2.6-image`) and the new T2I protocol (`wan2.6-t2i`).
  - Qwen-Image with input images (an edit, or references) goes to the generation surface, synchronously
    (`AioImageGeneration.call`): the synthesis surface answers it `400`, and so does the generation surface's async
    submit (both with an empty message through `ai.ctaigw.cn`, November 2026). Without input images it stays on
    the synthesis surface. An edit takes at most three input images (`max_input_images: 3`; a fourth answers `400`).
- **Video (Wan 2.x)**: `AioVideoSynthesis.async_call(model, prompt, size | resolution, ratio, duration, img_url, prompt_extend)` → task; poll `AioVideoSynthesis.fetch(task_id)`; result `output.video_url` (single temp OSS URL).
  - Text-to-video, legacy protocol (an exact `size` W*H): `wan2.6-t2v` (2–15 s, audio), `wan2.5-t2v-preview` (5/10 s,
    audio), `wan2.2-t2v-plus`, `wanx2.1-t2v-turbo`, `wanx2.1-t2v-plus` (5 s, silent)
    ([reference](https://www.alibabacloud.com/help/en/model-studio/legacy-wan-text-to-video-api-reference)).
  - `wan2.7-t2v`: a `resolution` tier (`720P`/`1080P`) and `ratio` instead of `size`; 2–15 s.
  - Image-to-video: `img_url` plus a `resolution` tier (nearest to the requested short side), no `size` or `ratio`
    (the output follows the image): `wan2.6-i2v`, `wan2.6-i2v-flash`, `wan2.5-i2v-preview`, `wan2.2-i2v-flash`,
    `wan2.2-i2v-plus`, `wanx2.1-i2v-turbo`, `wanx2.1-i2v-plus`
    ([reference](https://help.aliyun.com/en/model-studio/image-to-video-api-reference)).
- **Video (Wan 3.x, `wan3*`)**: the native body, posted with `X-DashScope-Async: enable` to
  `<video base>/services/aigc/video-generation/video-synthesis` (the SDK only sends `img_url`):
  `{model, input: {prompt, media: [{type, url}]}, parameters: {resolution, ratio, duration, audio, seed,
  prompt_extend, watermark}}`
  ([API reference](https://www.alibabacloud.com/help/en/model-studio/wan3-video-generation-api-reference)).
  - `media`: image parts by role (`first_frame`, `last_frame`, `reference_image`), `reference_video`,
    `reference_audio`. A first or last frame **cannot be combined with references**: a request carrying both keeps
    its frames and drops the references (logged as `dashscope_wan3_references_dropped_for_frames`). Reference mode
    keeps at most 10 images, 5 videos and 5 audio clips.
  - `parameters`: `resolution` is the tier nearest the requested short side (`480P`, `720P`, `1080P`) or the
    request's `resolution`; `ratio` the requested aspect ratio when Wan knows it (otherwise Wan's `adaptive`);
    `duration` clamped to 2–30 s (`-1`: the model chooses); `audio` from `include_audio`; `seed` within
    `[0, 2147483647]`; `prompt_extend` from `enhance_prompt`; `parameters.extra` is merged last. There is **no
    negative prompt**: the gateway [merges it into the prompt](../design/unification.md#best-effort).
  - The same native body serves **HappyHorse 1.1** (`happyhorse-1.1-t2v`: prompt only; `-i2v`: exactly one
    `first_frame`, no `ratio`; `-r2v`: every image as a `reference_image`, at most 9, cited as `[Image N]`; 3–15 s;
    `resolution`, `ratio`, `duration`, `seed`, `watermark` only —
    [reference](https://www.alibabacloud.com/help/en/model-studio/happyhorse-api-reference/)) and **`wan2.7-i2v`**
    (`first_frame`, `last_frame` and the first `reference_audio` as `driving_audio`; 720P/1080P, 2–15 s,
    `prompt_extend`, `input.negative_prompt` —
    [reference](https://www.alibabacloud.com/help/en/model-studio/image-to-video-general-api-reference)).
  - Models: `wan3.0-video`, `wan3.0-video-prime` (the faster one): 2–30 s, 30 fps, sound by default, up to 8
    shots in one prompt (`Shot N [start-end s]: …`, 2–5 s each,
    [prompt guide](https://www.alibabacloud.com/help/en/model-studio/wan3-video-generation-prompt-guide)).
- **Video (HappyWan, `happywan*`, released 2026-12-07)**: the Wan 3.x native body with more room
  ([API reference](https://www.alibabacloud.com/help/en/model-studio/happywan-video-generation-api-reference)).
  - **Workspace domain only**: HappyWan answers on `https://{WorkspaceId}.{region}.maas.aliyuncs.com/api/v1`, not on
    `dashscope.aliyuncs.com` (the DashScope domain gets no new features after 2026-09-30), so point the backend's
    `DASHSCOPE_VIDEO_BASE_URL` at the workspace domain (only the domain changes;
    [regions](https://www.alibabacloud.com/help/en/model-studio/regions)). A backend whose video base is a DashScope
    domain (or unset) does not offer the HappyWan models, so auto mode never tries them there; the backend's own
    `models` list or `DASHSCOPE_VIDEO_MODEL` still can, and a submit the DashScope domain then refuses says why.
  - `media`: as Wan 3.x (frames and references are exclusive; frames win), capped at 50 `reference_image`,
    10 `reference_video` and 10 `reference_audio` (each kind 45 s at most together, 2–45 s a clip).
  - `parameters`: `resolution` (480P/720P/1080P), `ratio` (Wan 3.x's set), `duration` clamped to 2–45 s (`-1`: the
    model chooses), `audio` from `include_audio`, `return_last_frame` from `include_last_frame` (its
    `last_frame_url` becomes the output's `cover_uri`), `output_format` from `file_format` (`mp4` or `mov`; another
    format is not sent), `watermark` (off by default). There is **no seed or `prompt_extend`** (best effort drops and
    logs them) and no negative prompt (merged into the prompt).
  - `reference_task_type` follows `parameters.operation`: `edit` or `extend` sends that task (with `ratio:
    adaptive`, and an edit `duration: -1`, as the API requires); `generate` or no operation leaves it `auto`, where
    the model infers text-, image- or reference-to-video from the media. `extra` can still name a task. An
    extension takes its video alone: HappyWan refuses anything else ("extend only supports reference_video",
    though the API's media table lists images and audio with it), so best effort leaves out frames, reference
    images and audio sent with `operation: extend` and lists them in `routing.adjustments`; the prompt names the
    characters by what Video 1 shows.
  - Usage: a poll's `output_video_duration` is the task's `duration_seconds` and its `input_video_duration` (the
    edited or extended video) its `input_duration_seconds`, fractions kept; Wan 2.x's `video_duration` still maps.
  - Models: `happywan`, `happywan-prime` (the faster one); `happywan-prime-us` (the US deployment scope, US (Virginia)
    only) is in the catalogue for an operator to pin. 24 fps, sound by default, prompts up to 25,000 characters,
    multi-shot by shot number or timestamp
    ([prompt guide](https://www.alibabacloud.com/help/en/model-studio/happywan-video-generation-prompt-guide)).
    Input and output video seconds are both billed, by the output's resolution. Built-in prices (Model Studio's
    International list, [model pricing](https://www.alibabacloud.com/help/en/model-studio/model-pricing), checked
    2026-12-11), output and input per second at 480P/720P/1080P: `happywan` $0.05/$0.10/$0.20 both ways;
    `happywan-prime` $0.068/$0.14/$0.28 out and $0.0408/$0.084/$0.168 in. Wan 3.0 likewise: `wan3.0-video`
    $0.05/$0.10/$0.20, `wan3.0-video-prime` $0.068/$0.14/$0.28, input seconds at the same rate. A task's cost is
    the seconds it reports made and read at those rates (`usage.cost_source: usage`); an operator with another
    rate (a reseller's, a region's) overrides it in `catalog.models`.
- **Sync vs async URL**: image calls carry `base_address=backend.base_url`
  (the `*_IMAGE_BASE_URL` sync endpoint); video calls carry
  `base_address=backend.extra["video_base_url"]` (the `*_VIDEO_BASE_URL` async
  endpoint, set by `config.py` when it differs from the image one). Per-call
  `base_address=` replaces the old module-global
  `dashscope.base_http_api_url` mutation.

## stability-sdk — `stability-sdk` v0.2.2 (legacy gRPC)

- **Client**: prefer REST `https://api.stability.ai/v2beta/...` via httpx (env `STABILITY_API_KEY`).
- **Sync vs async URL**: two `httpx.AsyncClient` instances — image (SD3/SDXL/Core/Ultra) on `base_url` (the `STABILITY_IMAGE_BASE_URL` sync endpoint) and video (SVD) on `backend.extra["video_base_url"]` (the `STABILITY_VIDEO_BASE_URL` async endpoint, set by `config.py` when it differs from the image one). For the real api.stability.ai both share one host, so the two clients collapse unless an operator pins them apart.
- **Image**: `POST /v2beta/stable-image/generate/sd3` (multipart: `prompt`, `model`, `seed`, `aspect_ratio`, `output_format`, `style_preset`; with an input image `image`, `mode=image-to-image` and `strength`, 0.6 unless asked). Models: `sd3.5-large`, `sd3.5-large-turbo`, `sd3.5-medium`, `sd3.5-flash`, `stable-image-core`, `stable-image-ultra`, `sdxl`. Returns `image` (base64) + `finish_reason`.
- **Video (SVD)**: `POST /v2beta/stable-video-generation` (multipart: `image`, `motion_bucket_id`, `fps`, `seed`). Async seed → poll for result (raw MP4 bytes). Stability discontinued this API on 2025-07-24, so the SVD models are retired in the catalogue ([release notes](https://docs.stability.ai/release-notes)).

## elevenlabs — `elevenlabs` v2.62.0 (SDK)

- **Speech and Instant Voice Cloning** use REST `/v1/text-to-speech/{voice_id}`
  (models `eleven_v4`, `eleven_v4_turbo`, `eleven_v3`, `eleven_multilingual_v2`, `eleven_flash_v2_5`, and the
  deprecated `eleven_turbo_v2_5`)
  and multipart `/v1/voices/add`. Gateway presets map to private native ids;
  clones retain credential affinity and background verification state. Neutral
  formats/rates/bitrates become encoding strings; WAV wraps PCM samples.
  **Voice Design** is `POST /v1/text-to-voice/design` (`voice_description`, `model_id` `eleven_ttv_v3` for Eleven
  v3/v4 targets else `eleven_multilingual_ttv_v2`, `text` or `auto_generate_text`), then `POST /v1/text-to-voice`
  with the first preview's `generated_voice_id`; that preview becomes the voice's preview.
  See [speech research and mappings](../design/audio.md).

- **Client**: `from elevenlabs import AsyncElevenLabs; AsyncElevenLabs(api_key=, base_url=|None, timeout=240.0)` (env `ELEVENLABS_MUSIC_API_KEY`/`ELEVENLABS_MUSIC_BASE_URL`, legacy `ELEVENLABS_API_KEY`/`ELEVENLABS_BASE_URL`). Required: `backend.api_key` else `ProviderNotConfiguredError("elevenlabs")`. No default base_url — `None` falls back to the SDK default.
- **Music**: `client.music.compose(...)` — an async generator that streams audio bytes from a single `POST /v1/music`. No task id to poll; the adapter mints a synthetic in-memory task (id `el-{uuid4.hex}`) that moves `pending -> running -> succeeded` as the stream completes on the first poll.
  - Models: `music_v1`, `music_v2` (default `music_v2`), `music_v2_5`.
  - `compose` kwargs: `prompt`, `model_id`, `output_format`, `music_length_ms` (= public duration seconds converted to ms and clamped to `[3000, 600000]`), `seed`, `force_instrumental`, section-duration adherence, and provenance signing.
  - `output_format` combines the neutral file format, sample rate, and bitrate as the SDK's `{codec}_{sample_rate}_{bitrate}` string. A bare file format uses the SDK's `auto` choice.
  - Forwarded extra knobs: `finetune_id`, `respect_sections_durations`, `store_for_inpainting`, `sign_with_c_2_pa`.
  - Audio delivery = streamed bytes (`async for chunk in client.music.compose(**kwargs)` joined with `b"".join`), base64-encoded into `audio_b64`. `_media_type` maps `audio_format` → MIME (`mp3`→`audio/mpeg`, `wav`→`audio/wav`, `ogg`→`audio/ogg`, `aac`→`audio/aac`, default `audio/mpeg`). `usage = MusicUsage(duration=request.duration)`.
  - Errors: any `Exception` from the stream → `ProviderRequestError(502)`; no audio bytes → `TaskFailedError`; unknown task id → 404; missing prompt (no text part) → `ProviderRequestError(400)`.

## azure — official `azure-cognitiveservices-speech` SDK

- **Client**: `azure.cognitiveservices.speech.SpeechConfig(subscription=api_key, region=extra.region)` or `SpeechConfig(subscription=api_key, endpoint=base_url)`. A key and region/endpoint are required. The SDK is imported when a configured backend is built. Model `azure-tts` (alias `gateway-audio-azure`) selects the Azure speech service; `extra.voice_presets` maps gateway voices to native voice names, defaulting to `en-US-AvaMultilingualNeural`.
- **Synthesis**: each request builds its own `SpeechSynthesizer(speech_config=config, audio_config=None)` and calls `speak_text_async(text).get()`. Locale/speed controls use escaped SSML and `speak_ssml_async(ssml).get()`. Blocking SDK work runs in `asyncio.to_thread`; the existing speech monitor caches terminal results without resubmission.
- **Output**: `SpeechSynthesisOutputFormat` maps MP3, RIFF WAV, raw mono S16LE PCM and Ogg Opus to SDK formats. Completed `result.audio_data` becomes an inline data URI with sample rate, one channel and `result.audio_duration`; usage includes input characters and duration. Encoding combinations and the 64 KiB UTF-8 message limit are preflighted for routing and estimates.
- **Configuration**: environment `AZURE_AUDIO_API_KEY` / `AZURE_AUDIO_REGION` (also `SPEECH_KEY` / `SPEECH_REGION`); a custom SDK endpoint uses `AZURE_AUDIO_BASE_URL` / `SPEECH_ENDPOINT`. Optional deployed custom-voice `extra.endpoint_id` and `extra.language` are applied to the SDK config. Named credential accounts inherit/override region and endpoint. HTTP proxies use `SpeechConfig.set_proxy` on Linux/Windows; SOCKS and HTTPS proxy URLs are rejected.
- **Errors and capabilities**: missing key or region/endpoint skips the backend; canceled/incomplete results, empty bytes and SDK exceptions become cached failed speech tasks. Gateway cloning, separate instructions, seeds, remote delivery and unsupported encoding combinations are excluded before a paid operation. See [speech research and mappings](../design/audio.md) for official sources and format details.

## fish — official `fish-audio-sdk` (`fishaudio`) v1.16.0

- **Client**: one `fishaudio.AsyncFishAudio(api_key=..., base_url=..., httpx_client=...)` per account, built from the
  gateway's own `httpx.AsyncClient` (240 s timeout, the backend's outbound proxy and the request/response logging
  hooks). `base_url` is the API root, `https://api.fish.audio` by default (`extra.audio_base_url` or `base_url`).
- **Speech** (`s3-pro`, `drama-3`, `s2.1-pro`, `s2-pro`, the deprecated `s1`; `s3-pro-free` when configured; alias
  `gateway-audio-fish`): `tts.convert(text, reference_id, speed, language, config=TTSConfig(format, sample_rate,
  mp3_bitrate | opus_bitrate, latency), model)`, which the SDK sends once as MessagePack to `POST /v1/tts` with the
  model in the `model` header. `default` sends no `reference_id` (the model's own voice); `extra.voice_presets` map
  gateway voices to Fish voice model ids, and owned voices are voice model ids. Output is inline MP3, WAV, PCM or
  Opus with its sample rate, one channel and, for WAV/PCM, its duration; usage carries the input characters.
- **Voice cloning**: `voices.create(title, voices=[...], texts, description, enhance_audio_quality, visibility=
  "private")` (`POST /model`, multipart). A model not yet `trained` keeps the clone running while the monitor reads
  `voices.get` (`GET /model/{id}`); `failed`, or ten minutes untrained, fails it.
- **Voice design**: `AsyncFishAudio.request("POST", "/v1/voice-design")` with the `model: voice-design-1` header
  (`extra.voice_design_model` overrides it) and `{"instruction", "n": 1, "reference_text", "language"}`; the
  candidate's WAV is saved with `voices.create` (transcript, `enhance_audio_quality=False`, its `signature` as
  `voice_design_signatures` when present) and returned as the preview. `extra.voice_design_api_key` /
  `voice_design_base_url` give both design calls their own client.
- **Configuration**: environment `FISH_AUDIO_*` (or `FISH_TTS_*`, else the SDK's `FISH_API_KEY`/`FISH_API_KEYS`)
  creates `fish-audio`; `FISH_VOICE_DESIGN_*` as for other providers. `extra.latency` is `normal`, `balanced` or
  `low`. See [speech research and mappings](../design/audio.md).
- **Errors**: SDK errors (`APIError` subclasses by status, `APIConnectionError`) fail the task once; synthesis and
  voice creation are never sent again. Instructions, seeds, remote delivery, prompt clips and encodings outside the
  documented ones are refused before any call.

## minimax — REST over `https://api.minimax.io`

- **Speech, voice cloning and voice design** use `/v1/t2a_v2`, `/v1/files/upload`, `/v1/voice_clone` and
  `/v1/voice_design` (an endpoint configured as `.../v1` keeps one `/v1`). Speech normalizes completed hex bytes or
  a temporary URL. Cloning uploads the sample (purpose `voice_clone`) and any prompt clip (purpose `prompt_audio`,
  sent as `clone_prompt` with its transcript) before creating a private native voice id; a sample transcript
  becomes `text_validation`, `preview_text` becomes `text` + `model` (the `demo_audio` URL is the voice's preview),
  and `normalize_volume` / `language` become `need_volume_normalization` / `language_boost`. Voice design sends
  `prompt` and `preview_text` (plus `model` when `extra.voice_design_model` names an aggregator's) to the design
  endpoint and key (`extra.voice_design_base_url` / `voice_design_api_key`, else speech's); the hex `trial_audio`
  is the preview. Env `MINIMAX_AUDIO_*` (or `MINIMAX_TTS_*`) and `MINIMAX_VOICE_DESIGN_*`.
  See [speech research and mappings](../design/audio.md).

- **Client**: two `httpx.AsyncClient`s (timeout 300, headers `{Authorization: Bearer {api_key}, Content-Type: application/json}`). The music client (`_client`) uses `backend.base_url or "https://api.minimax.io"` (env `MINIMAX_MUSIC_API_KEY`/`MINIMAX_MUSIC_BASE_URL`, legacy `MINIMAX_API_KEY`/`MINIMAX_BASE_URL`); the video client (`_client_video`) uses `backend.extra["video_base_url"]` when it differs (env `MINIMAX_VIDEO_API_KEY`/`MINIMAX_VIDEO_BASE_URL`), else collapses onto the music client. The real `api.minimax.io` serves both at one host. Required: `backend.api_key` else `ProviderNotConfiguredError("minimax")`.
- **Music**: `POST /v1/music_generation` (synchronous — a single blocking call returns `data.status` 1 = in progress or 2 = completed with audio inline). No job id; the adapter mints a synthetic in-memory task (id `mm-{uuid4.hex}`) and runs the POST on the first poll — `pending -> running -> succeeded`/`failed`. A `data.status` of 1 leaves the task `running` so a later poll re-issues the call.
  - Models: `music-3.0` (default), `music-2.6`, `music-cover`.
  - Body (`_build_body`): `model`, descriptive `prompt`, structured `lyrics`, `is_instrumental`, URL output, and `audio_setting`. Neutral sample-rate Hz and bitrate kbps become native `sample_rate` and bits-per-second. Reference audio becomes `audio_url` or `audio_base64`; lyric enhancement becomes `lyrics_optimizer`.
  - Forwarded extra knobs: `stream`, `lyrics_optimizer`, `audio_base64`, `cover_feature_id`.
  - Status mapping: `data.status` 1 → `running`, 2 → `succeeded`; `base_resp.status_code != 0` → `failed` (error from `base_resp.status_msg`). `extra_info.music_duration` → `MusicUsage(duration)`.
  - Audio delivery: `output_format == "url"` and `data.audio` starts with `http` → `audio_urls=[audio]`; else hex-decoded via `bytes.fromhex` and re-base64 into `audio_b64`. `_MIME_BY_FORMAT = {mp3:audio/mpeg, wav:audio/wav, pcm:audio/pcm}` (default `audio/mpeg`).
  - Errors: `httpx.HTTPError` → `ProviderRequestError(502)`; HTTP ≥400 → `ProviderRequestError` via `_map_status`; `base_resp.status_code != 0` → `TaskFailedError`; no audio → `TaskFailedError`; unknown task id → 404.
- **Video (H3)**: genuine two-phase async REST — `POST /v2/video_generation` → `{task_id}`, then `GET /v2/query/video_generation/{task_id}` → `{task:{status, content:{url, cover_url}}}`. The H3 `content[]` shape (typed `text` / `image_url`-with-role / `video_url` / `audio_url` parts) *is* the unified video schema's content shape, so the parts pass straight through.
  - Models: `MiniMax-H3` (768P/2K), `MiniMax-H3-Max` (5–15 s, 480P/768P), `MiniMax-H3-Highspeed` (768P),
    `MiniMax-H3-Lite` (480P/768P) — omni models; the content parts pick t2v / i2v / first-frame / reference / audio.
    Image-to-video and reference-to-video are mutually exclusive, so a request with a frame keeps it and drops its
    references (logged as `minimax_references_dropped_for_frames`).
  - Body (`_build_video_body`): `model`, `content` = `[p.model_dump(exclude_none=True) for p in request.content]`, then optional `duration` (int seconds), `resolution` (verbatim H3 token such as `768P`/`2K` — not derived from width/height), `ratio` (from `aspect_ratio(request)`), and a pass-through of provider-specific knobs the caller stashed in `request.extra` (e.g. `prompt_optimizer`, `watermark`).
  - Create: `POST /v2/video_generation` → reads `task_id`; honours a `base_resp.status_code != 0` error envelope when present; no `task_id` → `ProviderRequestError("minimax video create returned no task_id", 502)`. Returns a `pending` `UnifiedVideoTask`.
  - Poll: `GET /v2/query/video_generation/{task_id}` → `task`. Status mapping (`_VIDEO_STATUS_MAP`): `queued` → `pending`, `running`/`processing` → `running`, `succeeded` → `succeeded`, `failed` → `failed`, `cancelled` → `cancelled` (unknown status defaults to `running`). On `succeeded` reads `task.content.url` → `video_urls=[url]` and `task.content.cover_url` → `cover_url`; `succeeded` with no url → `failed` (defensive). On `failed`/`cancelled` the error comes from `task.error.message`/`task.error.code` (or the raw status). `task.model` → `model`.
  - Errors: `httpx.HTTPError` → `ProviderRequestError(502)`; HTTP ≥400 → `ProviderRequestError` via `_map_status`; `base_resp.status_code != 0` → `TaskFailedError`; no `task_id` → `ProviderRequestError`; no `task` in poll → `ProviderRequestError`.

## vidu — REST over `https://api.vidu.com`

Sources: the [model map](https://platform.vidu.com/docs/overview/model-map) and the API reference under
`https://platform.vidu.com/docs/api-reference/` (every page has a `.md` twin; the China site,
`platform.vidu.cn/docs`, documents a few forms the global one omits).

- **Client**: two `httpx.AsyncClient`s from `make_client` (timeout 180, headers `{Authorization: Token {api_key}, Content-Type: application/json}`). The image client (`_client`) uses `backend.base_url or "https://api.vidu.com"` (env `VIDU_IMAGE_API_KEY`/`VIDU_IMAGE_BASE_URL`, legacy `VIDU_API_KEY`/`VIDU_BASE_URL`); the video client (`_client_video`) uses `backend.extra["video_base_url"]` when it differs (env `VIDU_VIDEO_API_KEY`/`VIDU_VIDEO_BASE_URL`), else collapses onto the image client. Mainland-China accounts use `https://api.vidu.cn`. Required: `backend.api_key` else `ProviderNotConfiguredError("vidu")`. Vidu has no model-list API: use the built-in or manual model IDs in the console.
- **Tasks**: every generation is two-phase async REST. `POST /ent/v2/<surface>` → `{task_id, state, credits, created_at}`; `GET /ent/v2/tasks/{id}/creations` → `{state, err_code, credits, creations: [{url, cover_url, watermarked_url}]}` (URLs valid for 24 hours). States: `created`/`queueing` → `pending`, `processing` → `running` (unknown → `running`), `success` → `succeeded`, `failed` → `failed`, or `cancelled` when `err_code` is `UserCancelled`. The error is `"<err_code>: <meaning>"` from the error-code table. A success with no URL fails. A succeeded task's `credits` → `usage.extra.credits` (failed tasks are refunded).
- **Video surfaces** (`video_body`), picked from the content parts: the prompt alone → `text2video`; a `first_frame` → `img2video` (`images: [first]`); a `first_frame` and a `last_frame` → `start-end2video` (`images: [first, last]`); reference parts → `reference2video` (`images` from `reference_image`, `videos` from `reference_video`, `sounds` from `reference_audio`). A frame drops the references (logged `vidu_references_dropped_for_frames`); reference videos or voices a model does not document are dropped (logged). A `last_frame` alone, a reference request without an image, and a surface the model lacks are refused with `UnsupportedFeatureError` (400) before any call; the text and reference surfaces need a prompt (`ValidationError`).
  - Models and their surfaces (`VIDEO_MODELS`, model-map order): `viduq4-preview` (image, reference with voices; 3–16 s; 540p/720p/1080p/2K/4K), `viduq3-pro` (text, image, start-end; 1–16 s; 540p–1080p), `viduq3-pro-fast` (image, start-end; 720p/1080p), `viduq3-turbo` (all four; references 3–16 s), `viduq3` (reference), `viduq3-mix` and `viduq3-ad` (reference with voices; 3–15 s; 720p/1080p; no audio switch), `viduq3-drama` (reference with voices; 3–15 s; 16:9 or 9:16), `viduq2-pro` (image, start-end, reference with reference videos), `viduq2-pro-fast` and `viduq2-turbo` (image, start-end; 1–10 s), `viduq2` (text, reference), `viduq1` (all four; 5 s at 1080p), `viduq1-classic` (image, start-end; 5 s at 1080p), `vidu2.0` (image and start-end at 4 or 8 s, reference at 4 s and 360p/720p; 32 fps).
  - Body: `model`, the media, `prompt` (with `is_rec: false` on `img2video`, so the prompt is used as written: viduq4-preview recommends its own by default), `duration` (whole seconds, moved to the nearest the surface takes; a tie goes to the longer), `resolution` (from `resolution`, or the dimensions' area at 16:9: `360p`/`540p`/`720p`/`1080p`/`2K`/`4K`, moved to the nearest the surface offers; vidu2.0 makes 8 s at 720p only), `aspect_ratio` (text and reference surfaces only, the nearest offered; `auto`/`adaptive` → `auto` where offered; frames keep their own shape, logged `vidu_ratio_left_to_frames`), `audio` (from `generate_audio`, only where the surface documents the switch, else logged `vidu_audio_switch_dropped`), `seed`, `watermark` (Q1), `movement_amplitude` (from `motion_intensity`: below 85 `small`, below 170 `medium`, else `large`; Q1 frames and references, Vidu 2.0), `callback_url`, then `request.extra` verbatim (`off_peak`, `payload`, `voice_id`, `bgm`, `wm_position`, `wm_url`, `meta_data`, ...). An unknown (operator-pinned) model gets the fields as asked, without moving them.
  - Watermark: Vidu keeps the watermarked copy at `watermarked_url`, so a task created with `watermark: true` has the id `wm:<task_id>` and its poll returns that URL (falling back to `url`, logged).
- **Image** (`POST /ent/v2/reference2image`): `viduq2` (text-to-image, editing and reference-to-image from 0–7 images; 16:9, 9:16, 1:1, 3:4, 4:3, 21:9, 2:3, 3:2; 1080p/2K/4K) and `viduq1` (reference-to-image from 1–7 images; 1080p). Body: `model`, `prompt` (required), `images` (each input's URL or data URI), `seed`, `aspect_ratio` (the nearest offered; with input images and no ratio, `auto` keeps the first image's shape instead of the 16:9 default), `resolution`, `callback_url`, then `extra`. One image per task. Wrapped by `SyncImageTaskMixin`: the first poll creates the Vidu task and polls it every 2 s (about 5 minutes at most), and best effort turns `n > 1` into that many tasks, merged.
- **Errors**: Vidu rejects with `{code, reason, message, metadata.trace_id}`, sometimes under HTTP 200 → `ProviderRequestError` carrying `upstream_reason`/`upstream_message`; the reasons `TooManyRequests`, `QuotaExceeded` (concurrency) and `SystemThrottling` → 429 (a rate limit), other HTTP errors via `_map_status`; no `task_id` or a body that is not a JSON object → `ProviderRequestError`; timeouts → `ProviderTimeoutError`.
- **Catalogue**: `models/limits.py` turns each model's surfaces into flags (`supports_first_frame`, `supports_last_frame`, `supports_reference_image`/`_video`/`_audio`, `exclusive_frames_and_references`) and gives models without text-to-video `min_input_images: 1`, so auto mode never sends them a prompt alone; `viduq2` and `viduq1` have a second entry for images. Vidu prices in credits bought in RMB (1 credit = ¥0.03125), so no price is built in: set USD prices in `catalog.models`; one entry with both `per_second` and `per_image` prices `viduq2` or `viduq1` in both modalities.

## udioapi — REST over `https://udioapi.pro`

- **Client**: `make_client(backend.base_url or "https://udioapi.pro", timeout=180.0, headers={Authorization: Bearer {api_key}})` (env `UDIOAPI_MUSIC_API_KEY`/`UDIOAPI_MUSIC_BASE_URL`, legacy `UDIOAPI_API_KEY`/`UDIOAPI_BASE_URL`). Required: `backend.api_key` else `ProviderNotConfiguredError("udioapi")`.
- **Music**: Genuine two-phase async REST mirroring Suno's shape.
  - **Create**: `POST /api/v2/generate` body from `_build_body` → `{workId}` (or `data.task_id`); the upstream workId *is* the gateway task id (no synthetic store). Missing → `ProviderRequestError("udioapi create returned no workId")`.
  - **Poll**: `GET /api/v2/feed?workId=...` → `data.response_data[]` tracks; picks the first `complete` track else the last track. No tracks yet → `running` (queued).
  - Models: `chirp-v6`, `chirp-v6-mini`, `chirp-v6-wild`; the legacy `chirp-v4-0`, `chirp-v4-5`, `chirp-v4-5-plus`,
    `chirp-v5`, `chirp-v5-5` are still accepted but served by chirp-v6 (v5, v5-5) or chirp-v6-mini (the rest).
  - Body (`_build_body`): custom mode (when style, title, or negative prompt is present) uses native `prompt`, `style`, `title`, and `tags`; otherwise inspiration mode uses `gpt_description_prompt`. Neutral instrumental, vocal gender, style strength, novelty, and reference-audio strength map to the corresponding native controls.
  - Status mapping (`_STAGE_TO_STATUS`): track `status` `text`/`first` → `running`, `complete` → `succeeded`; `data.type` upper `FAIL` → `failed`; `track.fail_message`/`error_message` → `failed`.
  - Audio delivery = URL; on `complete` reads `track.audio_url` → `audio_urls=[url]`, `audio_media_type="audio/mpeg"`; `complete` with no URL → `failed` (moderation). `track.duration` → `MusicUsage(duration)`.
  - Errors: `httpx.HTTPError` → `ProviderRequestError(502)`; HTTP ≥400 → `ProviderRequestError` via `_map_status`; create with no workId → `ProviderRequestError`.

## mureka — REST over `https://platform.mureka.ai`

- **Client**: `make_client(backend.base_url or "https://api.mureka.ai", timeout=180.0, headers={Authorization: Bearer {api_key}})` (env `MUREKA_MUSIC_API_KEY`/`MUREKA_MUSIC_BASE_URL`, legacy `MUREKA_API_KEY`/`MUREKA_BASE_URL`). Required: `backend.api_key` else `ProviderNotConfiguredError("mureka")`.
- **Music**: Genuine two-phase async REST. The official docs render schemas client-side, so the adapter is tolerant of response field names via candidate fallbacks.
  - **Create**: `POST /v1/song/generate` body from `_build_body` → a task id read via `_first(data, _TASK_ID_FIELDS) or _first(data.data, _TASK_ID_FIELDS)` where `_TASK_ID_FIELDS = ("task_id", "taskId", "id")`; the upstream id is the gateway task id. Missing → `ProviderRequestError("mureka create returned no task_id")`.
  - **Poll**: `GET /v1/song/query/{task_id}` → `{status, audio_url, ...}`. `status` read from `data.status` or `data.task_status` (default `running`).
  - Models: `mureka-9.5`, `mureka-9`, `mureka-8`, `mureka-7.6`, `mureka-o2` — the `model` values `/v1/song/generate`
    accepts besides `auto` (lyrics <= 5000 chars, prompt <= 1024, `n` <= 3).
  - Body (`_build_body`): `model`, descriptive `prompt`, structured `lyrics`, `title`, style/negative tags, `instrumental`, `bpm`, integer duration, and seed. Neutral voice maps to `voice_id`; file format, sample rate, and bitrate form native `audio_config`.
  - Status mapping (`_STATUS_MAP`): `queued`/`pending` → `pending`, `running`/`processing` → `running`, `succeeded`/`success`/`completed` → `succeeded`, `failed`/`error` → `failed`.
  - Audio delivery = URL; on `succeeded` reads audio via `_first(data, _AUDIO_FIELDS)` where `_AUDIO_FIELDS = ("audio_url", "audioUrl", "url")` → `audio_urls=[audio]`, `audio_media_type="audio/mpeg"`; no URL → `failed` (error from `fail_message` or `"mureka task completed with no audio URL"`). `duration` from `data.duration` or `data.extra.duration` → `MusicUsage(duration)`. On `failed`, error from `fail_message`/`error`/`"mureka task failed"`.
  - Errors: `httpx.HTTPError` → `ProviderRequestError(502)`; HTTP ≥400 → `ProviderRequestError` via `_map_status`; create with no task_id → `ProviderRequestError`.

## acestep — REST, dual-mode (native self-hosted + completion cloud)

- **Client**: `make_client(backend.base_url, timeout=300.0, headers={Authorization: Bearer {api_key}} if api_key else {})` (env `ACESTEP_MUSIC_API_KEY`/`ACESTEP_MUSIC_BASE_URL`, legacy `ACESTEP_API_KEY`/`ACESTEP_BASE_URL`). **Self-hosted — no default cloud host**: requires `ACESTEP_BASE_URL` (i.e. `backend.base_url`) else `ProviderNotConfiguredError("acestep", "ACE-Step requires ACESTEP_BASE_URL to be set.")`. `api_key` is optional (header sent only when set).
- **Mode selection** (`_resolve_mode`): the same server speaks two modes (matching the official `acestep.sh` `api_mode`). `auto` (the default) picks **completion** when the base URL host ends with `acemusic.ai` — the cloud host fronts native `/release_task` with Cloudflare and its origin is chronically unreachable (CI sees `504 Gateway Timeout`, `retry-after: 120`, even with a valid key and the create-retry) — and **native** otherwise (self-hosted servers like `http://127.0.0.1:8001`). Force either with `backend.extra["acestep_api_mode"]` = `native` | `completion`. The official script and the sibling `speak` repo both use completion mode against `api.acemusic.ai`.
- **Native music**: Genuine two-phase async REST plus a binary download.
  - **Create**: `POST /release_task` body from `_build_body` (with a bounded retry — `_create_max_attempts=3`, backoff `0.5*2^n` — on transient `502`/`503`/`504`/timeouts; 4xx is raised immediately) → `data.task_id`; the upstream id is the gateway task id. Missing → `ProviderRequestError("acestep create returned no task_id")`.
  - **Poll**: `POST /query_result` body `{"task_id_list": [task_id]}` → `data[]`; finds the entry matching `task_id` (else `items[0]`), maps its integer `status` via `_STATUS_MAP = {0: running, 1: succeeded, 2: failed}` (default `running`). No entry → `running`.
  - **Fetch audio**: on `succeeded` parses `entry.result` (a JSON string, or a list/dict) → `parsed[0].file` (a path like `/v1/audio?path=...`); `GET` that path → raw bytes → base64 into `audio_b64`. If the fetch raises `ProviderRequestError`, falls back to `audio_urls=[absolute path]`.
  - **Native body (`_build_body`)**: `prompt`, structured `lyrics`, `thinking`/`use_format`/`use_cot_caption`/`use_cot_language`/`use_random_seed` (all `True` by default; `use_random_seed` flips to `False` when `seed` is set), vocal language, translated file format, `audio_duration`, `bpm`, combined `key_scale`, `time_signature`, `guidance_scale`, `seed`, `model`, `inference_steps`, and `batch_size` (from `n`). A continuation or reference audio part maps to `src_audio_path` (official field name) and defaults `task_type="cover"`; `audio_cover_strength`/`repainting_start`/`repainting_end` forward from `extra`.
  - **Completion music**: OpenAI-style single-phase — `POST /v1/chat/completions` returns the final result inline. Because there is no upstream job id to poll, the adapter mints a gateway-local task id (`acestep-<uuid>`) at create and runs the blocking call on first poll (the synthetic-task pattern shared with the MiniMax adapter; in-memory `_COMPLETION_TASKS`).
  - **Create (completion)**: `_create_completion_task` stores `{model, request, status:"pending"}` and returns a `pending` `UnifiedMusicTask`.
  - **Poll (completion)**: `_get_completion_task` — on first poll builds the body (`_build_completion_body`) and `POST /v1/chat/completions`; terminal results are cached so subsequent polls return the cached task. `choices[0].finish_reason == "error"` → `failed` (error from `_completion_error`: `detail`/`error.message`). Audio is read from `choices[0].message.audio[].audio_url.url` (a `data:audio/mpeg;base64,...` data URL → `audio_b64` via `_data_url_b64`); no audio → `failed`. `message.content` (string) → `task.lyrics`. `usage.duration`/`metas.duration` → `MusicUsage(duration)`. HTTP ≥400 → `ProviderRequestError`; non-JSON → `TaskFailedError`.
  - **Completion body (`_build_completion_body`)**: `model` (prefixed `acemusic/` when it has no `/`; default `acemusic/acestep-v15-turbo`), `messages=[{role:"user", content}]` where content is the string `"<prompt>{p}</prompt>\n<lyrics>{l}</lyrics>"` for text-only or a parts array `[{type:text,text},{type:input_audio,input_audio:{data,format}}]` when source audio is given (via `_completion_message`/`_decode_audio_input`), `stream:false`, `thinking`/`use_format`/`use_cot_caption`/`use_cot_language` `True`, and `audio_config={format, vocal_language?, duration?, bpm?, key_scale?, time_signature?}`; optional `guidance_scale`/`seed`/`batch_size`; `sample_mode`/`task_type`/`audio_cover_strength`/`repainting_start`/`repainting_end` forward from `extra`.
  - Models: `acestep-v15-turbo`, `acestep-v15-xl-turbo`, `acestep-v15-base`, `acestep-v15-sft`, `acestep-v15-xl-base`,
    `acestep-v15-xl-sft`, `acestep-v15-turbo-shift3`, `ace-step-1.5`.
  - Audio delivery = inline base64 (native: bytes fetched via `_fetch_audio`; completion: data-URL payload via `_data_url_b64`); native fallback to `audio_urls=[absolute path]` on fetch failure. `_media_type_for` maps `flac`→`audio/flac`, `mp3`→`audio/mpeg`, `opus`→`audio/ogg`, `aac`→`audio/aac`, `wav`/`wav32`→`audio/wav`, default `audio/mpeg`. Native `parsed[0].metas.duration` → `MusicUsage(duration)`; `parsed[0].lyrics` → `task.lyrics`. No result → `failed`; no file/audio → `failed`.
  - Errors: `httpx.HTTPError`/transport error → `ProviderRequestError(502)`; HTTP ≥400 → `ProviderRequestError` via `_map_status`; create with no task_id → `ProviderRequestError`; audio-fetch HTTP ≥400 → `ProviderRequestError`; non-JSON completion response → `TaskFailedError`.
