# Provider-neutral speech, voice cloning and voice design

Research checked against official documentation on 2026-10-03; MiniMax speech and cloning, and every provider's
voice design, re-checked on 2026-12-14, when Fish Audio was added; word timings (ElevenLabs, MiniMax) checked on
2026-12-22. Speech is the `audio` output modality. Music continues to use `/v1/music`.
Voice cloning creates reusable speaker identities from recordings through `/v1/voices`, and voice design creates
them from a description through `/v1/voices/designs`; a voice's selected audio model identifies its hosting
speech service.

## Provider research and mappings

| Adapter | Speech call and result | Clone operation | Controls and constraints |
|---|---|---|---|
| OpenAI | `POST /v1/audio/speech`; binary audio | Upload a consent recording to `/v1/audio/voice_consents`, then submit `audio_sample` and its consent id to `/v1/audio/voices` | 4,096 text characters; speed 0.25–4; MP3, Opus, AAC, FLAC, WAV, PCM. Separate instructions on GPT speech models. PCM is fixed 24 kHz mono S16LE. Every speech model is deprecated (2026-10-01) and shuts down on 2027-01-06. |
| ElevenLabs | `POST /v1/text-to-speech/{voice_id}`; binary audio | Multipart `/v1/voices/add`, with one or more `files`, returns a voice id and verification flag | v4 and Multilingual v2: 10,000 characters; Flash/Turbo v2.5: 40,000; v3: 5,000. Speed 0.7–1.2 (v4 and v4 Turbo have no speed setting); language and seed where supported. Encoding combines codec, sample rate and bitrate. |
| MiniMax | `POST /v1/t2a_v2`; completed hex audio or a temporary URL | Upload a file with purpose `voice_clone` (and a prompt clip with purpose `prompt_audio`), then call `/v1/voice_clone` using the uploaded file ids and a gateway-generated native voice id | Under 10,000 characters; speed 0.5–2; MP3, PCM, FLAC, WAV, Opus. Rates 8/16/22.05/24/32/44.1 kHz; MP3 bitrates 32/64/128/256 kbps. |
| Azure | Official Speech SDK `SpeechSynthesizer.speak_text_async` / `speak_ssml_async`; in-memory `audio_data` | Not exposed by this adapter | 64 KiB escaped UTF-8 synthesis message; speed 0.5–2; MP3, WAV, mono S16LE PCM, Ogg Opus. Locale control via SSML on compatible multilingual voices. |
| Google (Gemini 3.8 TTS) | `POST /v1beta/interactions`; inline WAV (or raw PCM) | Not exposed (voice design only) | 8,192 input tokens; WAV or PCM at 8/16/24 kHz; instructions become the turn's `speech_metadata.style`; `language` goes in `speech_config`. No speed or seed. |
| DashScope (Qwen-Audio-TTS, CosyVoice) | `POST /api/v1/services/audio/tts/SpeechSynthesizer`; a 24-hour URL, downloaded for inline delivery | Not exposed (voice design only) | Speed 0.5–2; MP3, WAV, PCM, Opus; 8–48 kHz (Opus: 8/12/16/24/48 kHz, 6–510 kbps); seed 0–65535; one language hint; instructions. |
| Fish Audio (S3 Pro, Drama 3, S2, S1) | Official SDK `tts.convert`: `POST /v1/tts` (MessagePack, the model in a `model` header); the whole audio | SDK `voices.create`: `POST /model` with 1–20 recordings and optional transcripts makes a private voice model, trained before use | No published text limit; speed 0.5–2; MP3 32/44.1 kHz at 64/128/192 kbps, WAV/PCM 16-bit mono at 8/16/24/32/44.1 kHz, Opus 48 kHz at 24–64 kbps; a BCP-47 `language` for text normalization. Directions are written in the text, so no instructions or seed. |

OpenAI custom voices require approved account access, a matching speaker sample
and consent recording, samples no longer than 30 seconds, and uploads no larger
than 10 MiB. Its consent recording must use a published phrase in the declared
language. Gateway cloning is disabled for OpenAI until the operator sets
`voice_cloning_enabled: true`. This flag declares account eligibility; upstream
access and recording checks still apply. Legacy `tts-1`/`tts-1-hd` are served
for built-in speech but are excluded from cloning and cloned-voice reuse.
See the official [speech API](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create)
and [custom voice guide](https://developers.openai.com/api/docs/guides/custom-voices).
OpenAI deprecated `gpt-4o-mini-tts`, `tts-1` and `tts-1-hd` on 2026-10-01 with a shutdown on 2027-01-06; the suggested
replacement, `gpt-realtime-2.1-mini`, runs on the Realtime API and is not served by `/v1/audio/speech`
([deprecations](https://developers.openai.com/api/docs/deprecations)), so the catalogue names no replacement.

ElevenLabs Instant Voice Cloning accepts multiple uploaded samples. The gateway
exposes the verification flag and keeps the clone running until its background
monitor observes that verification is complete. Clients complete any required
verification through the upstream account; public polling stays non-blocking.
The gateway does not implement professional voice training. High bitrate and
sample-rate options may require a higher upstream plan. WAV delivery uses native
PCM samples wrapped in a mono 16-bit WAV header, preserving the requested rate.
Language control is rejected on Multilingual v2 because the upstream does not
support that control. See [TTS](https://elevenlabs.io/docs/api-reference/text-to-speech/convert),
[instant cloning](https://elevenlabs.io/docs/api-reference/voices/ivc/create),
[voice verification observations](https://elevenlabs.io/docs/api-reference/voices/get),
[model limits](https://elevenlabs.io/docs/overview/models), and
[speed control](https://elevenlabs.io/docs/help-center/product/core-capabilities/text-to-speech/can-i-change-the-pace-of-the-voice).
Turbo v2.5 is documented as deprecated in favor of Flash v2.5. Its 40,000
character ceiling here is inferred from the provider's stated functional
equivalence to Flash v2.5; Flash has an explicit published limit. The gateway's
fast alias targets Flash, and Turbo remains available for explicit requests; the
catalogue marks it deprecated (ElevenLabs publishes no date, so the entry carries
the day the listing was checked, 2026-10-29). Eleven v4 (`eleven_v4`, 10,000
characters) and Eleven v4 Turbo (`eleven_v4_turbo`, no published limit) offer only
Stability and Similarity settings, so their catalogue entries accept speed 1.0
only ([Eleven v4](https://elevenlabs.io/docs/overview/capabilities/text-to-speech/eleven-v4)).

MiniMax accepts one MP3/M4A/WAV cloning sample, 10–300 seconds long, at most
20 MB. Since its 2026 clone API the request can also carry a prompt clip of the
same speaker, under 8 seconds, with its transcript (`clone_prompt`, a sample with
`role: "prompt"` here), the sample's own transcript, which MiniMax checks by ASR
(`text_validation`, up to 200 characters, a `transcript` on the sample), preview
text read once with the clone's model (`text` + `model`, returned as the voice's
`preview` URL), `need_volume_normalization` (`normalize_volume`) and
`language_boost` (`language`). Unused clones expire after seven days. Voice
creation fees are incurred on the first speech use: $1.5 a clone and $3 a
designed voice, built into the catalogue with the per-character speech prices
(speech-2.8/2.6/02 HD $100 and Turbo $60 per million characters, checked
2026-12-14). MiniMax lists speech-2.8 as current, 2.6 and 02 as legacy, and no
longer lists speech-01 (T2A still accepts it), which the catalogue deprecates
from 2026-12-14. Audio URLs expire after 24 hours. A non-streaming incomplete
response has no usable provider job id and is treated as failure, never as
permission to submit the same synthesis again. An aggregator can serve MiniMax's
API under its own names: the ctaigw aggregator answers `.../v1/t2a_v2` and
`.../v1/voice_design` for `minimax-speech-2.8-hd`/`-turbo` (catalogued with
speech-2.8's limits and prices) and routes voice design by the model name
`minimax-voice-design`, which the backend's `extra.voice_design_model` sends.
An endpoint configured as `.../v1` does not double MiniMax's `/v1` paths. See [speech](https://platform.minimax.io/docs/api-reference/speech-t2a-http),
[cloning](https://platform.minimax.io/docs/api-reference/voice-cloning-clone),
[file uploads](https://platform.minimax.io/docs/api-reference/file-management-upload),
and the machine-readable [speech](https://platform.minimax.io/docs/api-reference/speech/t2a/api/openapi.json)
and [cloning](https://platform.minimax.io/docs/api-reference/speech/voice-cloning/api/openapi.json) schemas.

Fish Audio (`type: fish`) goes through the official Python SDK, `fish-audio-sdk` (`fishaudio.AsyncFishAudio`),
given the gateway's own httpx client so the outbound proxy and request logging apply. Speech is `tts.convert`;
`reference_id` is the voice model, and none speaks with the model's default voice (the `default` preset).
`s3-pro` is Fish Audio's recommended model (68 languages, `[bracket]` directions, paired tags such as `<whisper>`,
multi-speaker `<|speaker:N|>` dialogue); `drama-3` directs performances line by line; `s2.1-pro` and `s2-pro` are
legacy; `s1` was deprecated on 2026-10-08 and retires on 2026-12-31, after which Fish Audio serves it with `s3-pro`
(the catalogue retires it that day). `s3-pro-free`, S3 Pro at $0 under fair-use limits for testing, is served only
when configured (`extra.audio_model` or `models.audio`), so cost-optimized routing never moves production speech to
it by itself. A model header Fish Audio does not recognize falls back to `s3-pro`. `language` only selects how
numbers, dates and symbols are spelled out; there is no separate instructions field (directions such as
`[whispers sweetly]` are written in the text; S1 takes a fixed set of `(parenthesis)` tags) and no seed, so both
are refused. `extra.latency` (`normal`, `balanced` or `low`) trades time to first audio for stability; the API's
default is `balanced`. A WAV streamed with placeholder sizes in its header gets the sizes of the audio received.

A Fish Audio clone is a private voice model (`voices.create`): up to 20 WAV, MP3, M4A or Opus recordings, each
with its transcript or none (the API then transcribes them), a description, and `enhance_audio_quality`, which
removes background noise and levels the recordings together, so `remove_background_noise` and `normalize_volume`
map to it and must agree when both are given. A prompt clip, language, preview text and consent recording are
refused. The model trains after it is accepted (`state`: created, training, trained or failed); with fast
training most return already trained, and the background monitor reads the rest (`voices.get`, which the speech
key's `tts:write` scope allows) until it is trained, keeping the clone `running` without asking the client for a
verification; a model that fails, or is not trained within ten minutes, fails the clone. A voice model speaks with
every Fish Audio speech model. Fish Audio's price list bills speech by the UTF-8 bytes of the text ($15 per million
for `s3-pro`, `s2.1-pro`, `s2-pro` and `s1`; $50 for `drama-3`, whose $10 launch price ended on 2026-12-14; $0
for `s3-pro-free`) and voice design at $0.01 a successful request, and names no charge for creating a voice
model: the catalogue prices speech with `per_utf8_byte`, a clone at $0 and a designed voice at $0.01 (checked
2026-12-14). Scoped keys need `tts:write` to speak, `models:write` to clone, and `voice_design:write` with
`models:write` to design. See [text to speech](https://docs.fish.audio/api-reference/endpoint/openapi-v1/text-to-speech),
[voice models](https://docs.fish.audio/api-reference/endpoint/model/create-model),
[voice design](https://docs.fish.audio/api-reference/endpoint/openapi-v1/voice-design),
[models](https://docs.fish.audio/developer-guide/models-pricing/models-overview),
[pricing](https://docs.fish.audio/developer-guide/models-pricing/pricing-and-rate-limits) and
[key scopes](https://docs.fish.audio/developer-guide/getting-started/api-keys-and-scopes).

Azure uses `type: azure` and the gateway model id `azure-tts`; the
`gateway-audio-azure` alias resolves to it. Authentication uses `api_key` plus
`extra.region`, or `api_key` plus a full SDK endpoint in `base_url`. The SDK
wait runs in a worker thread, and each request has its own config and
synthesizer with `audio_config=None`. Synthesis runs once through the shared
background monitor; cancellation, SDK exceptions and empty audio become
cached failures. Output includes mono channel count, the chosen sample rate,
audio duration, and input character usage.

The default voice is `en-US-AvaMultilingualNeural`, with operator aliases in
`extra.voice_presets`. `language` accepts locales such as `fr-FR`; changing a
voice's language requires multilingual support. Speed uses escaped SSML prosody. Spoken text remains text,
including angle brackets and ampersands. MP3 defaults to 24 kHz / 48 kbps and
supports 16 kHz at 32/64/128 kbps, 24 kHz at 48/96/160 kbps, or 48 kHz at
96/192 kbps. WAV/PCM support 8/16/22.05/24/44.1/48 kHz. Ogg Opus supports
16/24/48 kHz with fixed codec bitrate. WAV/PCM/Opus default to 24 kHz.
Separate instructions, seeds, remote delivery and gateway cloning are rejected
before synthesis. A deployed custom voice can be configured as a preset with
`extra.endpoint_id` and `extra.language` where required by its endpoint.
The native SDK supports HTTP outbound proxies on Linux and Windows via
`SpeechConfig.set_proxy`; other proxy schemes are rejected. For local Linux
installations, install the SDK's required OpenSSL and ALSA libraries.
See Microsoft's [synthesis guide](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/how-to-speech-synthesis),
[SSML controls](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-synthesis-markup-voice),
[output formats](https://learn.microsoft.com/en-us/python/api/azure-cognitiveservices-speech/azure.cognitiveservices.speech.speechsynthesisoutputformat),
[quotas](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-services-quotas-and-limits),
and [SDK installation](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/quickstarts/setup-platform?pivots=programming-language-python).

## Voice design

`POST /v1/voices/designs` makes a reusable voice from a description: no
recording of a real person is involved, so it takes no consent. The finished
voice resource has `kind: "designed"` and a `preview` of itself (left out of
`GET /v1/voices` lists), and it is used like a clone through its `voice_...` id,
bound to its backend and credential account. Where several previews come back
(ElevenLabs), the first one is saved as the voice.

Named design models appear in `GET /v1/models?modality=audio`. Clients can
request a design ID directly, even if the backend has no active speech model.
The same ID works for design estimates. Speech synthesis and cloning use the
separate speech list. DashScope requires a speech target when creating a voice.
When a client requests `voice-enrollment` directly, the gateway chooses the
first enabled speech model or, if none is enabled, `qwen-audio-3.1-tts-plus`.
This choice leaves the backend’s speech settings unchanged.

| Adapter | Design call | Request | Voice and preview |
|---|---|---|---|
| MiniMax | `POST /v1/voice_design` | `prompt` (the description), `preview_text` (required, up to 500 characters), and `model` when an aggregator ID is explicitly configured | `voice_id` (`ttv-voice-...`) for every speech model. Hex `trial_audio`. $3 a voice on first use, with preview text billed as speech. |
| ElevenLabs | `POST /v1/text-to-voice/design`, then `POST /v1/text-to-voice` | `voice_description` (20–1,000 characters), `model_id` (defaults to `eleven_ttv_v3` for Eleven v3/v4 targets, else `eleven_multilingual_ttv_v2`, overridable with `extra.voice_design_model`), `text` (100–1,000) or `auto_generate_text` | A library voice for every model; base64 preview (MP3). Billed by preview characters. |
| Google | `POST /v1beta/voices` | `store: true`, `type: "prompted"`, `display_name`, `prompted.input`, optional `language_code`; no preview text | A stored `voice_...` id for both Gemini 3.8 TTS models (200 a project, a year without use); a WAV `sample_audio`. |
| DashScope | `POST /api/v1/services/audio/tts/customization` | `model: "voice-enrollment"`, `action: "create_voice"`, `target_model`, `voice_prompt` (up to 500 characters), `preview_text` (15–200), `prefix`, optional `language_hints` (zh/en) | A voice bound to its `target_model`: speech with it routes only to that model. Base64 WAV preview. 1,000 voices an account; creation is free. |
| Fish Audio | `POST /v1/voice-design` (header `model: voice-design-1`, through the SDK's `request`), then `voices.create` (`POST /model`) | `instruction` (the description, up to 2,000 characters), `n: 1`, optional `reference_text` (up to 150 characters; the API's guide says 300, its schema 150) and `language` | The one candidate saved as a private voice model for every speech model, with its transcript and the candidate's `signature` when it has one (`voice_design_signatures`); the candidate's base64 WAV is the preview. $0.01 a successful design request; trained like a clone before use. |

Researched and not designed by the gateway: OpenAI's prompt-to-voice
(`/v1/audio/voices` with `type: "prompt"`) makes voices that work only with
GPT-Live, not with `/v1/audio/speech`; Azure Speech has no voice design from a
description; xAI's custom voices are clones from a recording (API creation is
Enterprise-only); Vidu and Mureka offer cloning but no design; Volcengine's
Doubao Speech designs voices only into prepaid `S_` voice slots through its own
speech API and key, which the gateway's Ark adapter does not use. Each refusal
is a `supports_voice_design: false` (or no design capability), so the router
never sends a design there.

## Contract

Speech follows the existing strict `{model, input, parameters, routing,
metadata}` envelope. `input` is a nonempty ordered list of text parts joined
with newlines. `parameters.voice` defaults to the portable `default` preset.
Other neutral controls are `instructions`, `language` (ISO code), `speed`,
`file_format`, `sample_rate_hz`, `bitrate_kbps`, `delivery`, `seed` and `timestamps`. Every
requested control must fit the selected model/adapter. Unknown fields and
unsupported encoding combinations do not silently become upstream options.

### What a model takes

A control that does not fit is refused with a `422` before any provider call, so a client that works with whichever
model an operator serves reads what the model takes first, from `/v1/models/limits?modality=audio`:

| Limit | Says |
|---|---|
| `supports_voice_design`, `supports_voice_cloning` | whether `POST /v1/voices/designs` and `POST /v1/voices` can use the model |
| `supports_preview_text` | whether a voice design takes `parameters.preview_text` (Gemini writes its own and refuses one). Where it does, 100 to 150 characters suit every provider |
| `supports_instructions` | whether speech takes `parameters.instructions` |
| `supports_seed` | whether speech takes `parameters.seed`. 0 to 65535 suits every provider that has one |
| `supports_language`, `supported_languages` | whether speech takes `parameters.language` as an ISO 639 code (`fr`), and which codes when the provider lists them. Azure takes only a locale (`fr-FR`), so it does not declare it |
| `supports_word_timestamps` | whether speech can return when each word is spoken (below) |
| `min_speed`, `max_speed`, `supported_file_formats`, `supported_sample_rates`, `max_prompt_chars` | the ranges of the other controls |

The router excludes a model documented not to take what a request asks for (`limits` in the estimate), and the
adapter's own preflight has the last word; `tests/test_speech_timestamps.py` holds each published limit to what its
adapter accepts. A model the catalogue does not know declares none of them; an operator adds them under
`catalog.models.<id>`.

### Word timings

`parameters.timestamps: "word"` asks for the time of every word: the output carries
`words: [{text, start_seconds, end_seconds}]`, in the names of a [transcript's words](transcription.md), relative to the
start of the audio. Captions, dubbing and animation need no second pass through speech recognition. A word is a run of
characters without white space, so punctuation stays with its word and a line of Chinese or Japanese is one word.

| Adapter | Source |
|---|---|
| ElevenLabs | `POST /v1/text-to-speech/{voice_id}/with-timestamps` (the same body and formats): base64 audio and the start and end of every character of the text (`alignment`), grouped into words ([reference](https://elevenlabs.io/docs/api-reference/text-to-speech/convert-with-timestamps)) |
| MiniMax | `subtitle_enable: true` with `subtitle_type: "word"`: `data.subtitle_file` is the URL of a JSON file of segments with `timestamped_words` in milliseconds ([schema](https://platform.minimax.io/docs/api-reference/speech/t2a/api/openapi.json)), downloaded without credentials. Measured on 2026-12-22 (speech-2.8-turbo): the "words" are tokens, that is parts of words, punctuation marks and spaces (`Ro`, `s`, `ie`, `.`), and a line break has no token at all, so the gateway joins them by white space and by their offsets in the text |

The other adapters have no such answer and refuse the parameter. Speech is paid for when it returns, so timings that
are missing or cannot be read never fail the task and never make the speech again: the output comes without `words`,
and `speech_timestamps_missing` is logged.

Cloning uses the same envelope, plus required `consent`:

```json
{
  "input": [{"type": "audio", "uri": "data:audio/wav;base64,BASE64"}],
  "parameters": {"name": "Narrator"},
  "consent": {"granted": true},
  "metadata": {"speaker": "narrator"}
}
```

`parameters` can also include `description` and `remove_background_noise`
where supported. A consent-recording route includes `consent.recording_uri`
and `consent.language`. The attestation does not fabricate an upstream consent
id or bypass the provider's checks. Remote audio uses HTTP(S); inline audio
uses a validated base64 audio data URI. Local files and URI credentials are
rejected. Downloads have byte and redirect limits, resolve only public IPs,
pin the validated IP for the connection, preserve TLS verification/SNI, and
send no provider credentials. Providers enforce encoded sample-duration and
speaker requirements; the gateway checks transport size and format limits.

| Method | Path | Resource |
|---|---|---|
| POST | `/v1/audio` | Accept speech, return 202 and `aud_...` |
| GET | `/v1/audio/{audio_id}` | Read cached speech task |
| POST | `/v1/voices` | Accept cloning, return 202 and `voice_...` |
| POST | `/v1/voices/designs` | Accept voice design, return 202 and `voice_...` |
| GET | `/v1/voices/{voice_id}` | Read preset or cached clone task |
| GET | `/v1/voices` | List configured presets and this key's clones |
| POST | `/v1/audio/estimate` | Plan speech without upstream generation |
| POST | `/v1/voices/estimate` | Plan cloning without upstream uploads |
| POST | `/v1/voices/designs/estimate` | Plan voice design without upstream calls |

Successful clone ids can be used directly as `parameters.voice` once
`verification_required` is false. Native voice ids, consent ids, provider
names, and account ids stay internal. Retrieval, listing, reuse and estimates
enforce ownership and current backend authorization. A reusable clone binds
speech selection to its creating backend **and credential account**. Fallback
may choose another compatible model on that account; it cannot select another
speaker or credential. Presets can have different native speakers on each
backend and are deliberately distinct from owned clones.

Both creates support idempotency keys, including across REST and MCP. Replays
return the original create representation; changed bodies return 409. Reads
support ETags and 304. The monitor owns all generation and verification I/O,
and task GETs read cached snapshots. A synchronous adapter accepts a synthetic
task and executes the paid operation once in the background; failure is cached
terminally. Automatic submission fallback does not re-run a failed synthesis
after an asynchronous task has already been accepted.

MCP adds `create_audio`, `get_audio`, `create_voice`, `design_voice`, `get_voice`, and
`list_voices`. `estimate_cost` supports `audio`, `voice` and `voice_design`; cloning requires
the same `consent` and name as REST. `/v1/models` and `/v1/models/limits` accept
`modality=audio`, including documented cloning capability, formats, speeds,
text/sample limits and lifecycle.

## Operator configuration

```yaml
backends:
  - name: speech-primary
    type: openai
    api_key: ${OPENAI_AUDIO_API_KEY}
    tags: [speech]
    extra:
      audio_only: true
      voice_cloning_enabled: true # eligible accounts only
      voice_presets:
        narrator: alloy
        warm: coral
  - name: speech-fallback
    type: elevenlabs
    api_key: ${ELEVENLABS_AUDIO_API_KEY}
    tags: [speech]
    extra:
      audio_only: true
      voice_presets:
        narrator: JBFqnCBsd6RMkjVDRZzb
keys:
  - id: application
    key: ${GATEWAY_API_KEY}
    allow_tags: [speech]
    default_audio_backend: speech-primary
```

Named accounts use existing `credentials` configuration; their voice clones
remain private to that credential. `extra.audio_model` extends the served
catalogue. REST speech adapters accept `extra.audio_base_url` to override the
shared endpoint; Azure uses `base_url` for its SDK endpoint. The existing
outbound proxy applies to speech calls and sample downloads. Environment-only
deployments support `OPENAI_AUDIO_*`, `ELEVENLABS_AUDIO_*`, and `MINIMAX_AUDIO_*`, `GOOGLE_AUDIO_*`, `DASHSCOPE_AUDIO_*` and
`FISH_AUDIO_*` (Fish Audio also takes its SDK's own `FISH_API_KEY`/`FISH_API_KEYS`)
(`API_KEY`/`API_KEYS`, `BASE_URL`, `MODEL`, `OUTBOUND_PROXY`); `<PROVIDER>_TTS_*`
is a synonym (the `AUDIO` spelling wins). A split audio key
creates a separate `<provider>-audio` backend; legacy shared provider keys also
serve audio. Set `DEFAULT_AUDIO_PROVIDER` to select the default backend.
`<PROVIDER>_VOICE_DESIGN_API_KEY`, `_BASE_URL` and `_MODEL` give voice design its
own key (`extra.voice_design_api_key`, kept only when it differs from the speech
key), endpoint (`extra.voice_design_base_url`) and upstream model name
(`extra.voice_design_model`); a design key alone also creates the backend. The
key must reach the same upstream account as speech, which speaks the voice.

An explicit `models.voice_design` list takes precedence over `extra.voice_design_model`.
Clients can still request an enabled speech model for a design. The adapter
uses that model’s usual design ID if allowed, otherwise the first listed ID.
An empty list disables new designs for routing and estimates without affecting
speech or cloning.

Azure accepts `AZURE_AUDIO_API_KEY`/`AZURE_AUDIO_API_KEYS`,
`AZURE_AUDIO_REGION`, `AZURE_AUDIO_BASE_URL`, `AZURE_AUDIO_MODEL`, and
`AZURE_AUDIO_OUTBOUND_PROXY`, creating `azure-audio`. Shared `AZURE_API_KEY` /
`AZURE_API_KEYS`, `AZURE_REGION`, `AZURE_BASE_URL`, and `AZURE_OUTBOUND_PROXY`
are fallbacks. The official SDK quickstart variables `SPEECH_KEY`,
`SPEECH_REGION`, and `SPEECH_ENDPOINT` are also accepted. Named credentials can
override `extra.region` and `base_url` per account. Azure prices remain unknown
until the operator configures the applicable `azure-tts` character/request rate.

Prices vary by model and contract. Operators set `catalog.models.<id>.price`
using `per_character` (or `per_utf8_byte`) and/or `per_request` for speech, `per_clone` for voice
cloning and `per_design` for voice design, all in USD. `per_clone` and
`per_design` are complete voice prices and do not add the speech `per_request`
charge (preview text that a provider bills as speech is not included). Clone estimates do not reuse speech character rates;
unknown-length speech is not priced using a fabricated duration. Estimates,
reservations, budget scopes, and terminal settlement use the existing ledger.
Only official list prices are built in (MiniMax's and Fish Audio's, checked 2026-12-14). `per_utf8_byte` prices
speech by the UTF-8 size of its text, as Fish Audio bills it, so text in Chinese or Japanese costs about three times
its characters. Missing operation prices stay
unknown and are excluded by budgets/cost caps unless the existing unpriced
budget policy is enabled.

## Voices outlive the gateway

A task is polled for minutes; a voice is an identity that a client goes on using for months, and nobody else can name
it: its `voice_...` id is the gateway's own, and its native id is never shown. So a ready voice is kept on disk.

- **What is kept.** When a clone or design is ready (`succeeded`, no verification pending), the gateway writes its
  record (the id, the owner key's id, the backend, the model, metadata and the idempotency key with its first answer)
  and what speaking with it needs (its name, kind, native id, credential account and the one speech model it may be
  bound to) to one private JSON file. The preview is not kept: after a restart the voice answers without one.
- **Where.** `VOICES_STATE_PATH` (YAML `voices.state_path`), else `voices.json` beside `MANAGEMENT_CONFIG_PATH`, on the
  volume that keeps the management configuration. With neither, voices last as long as the process, and the gateway
  says so when it starts (`voices_not_persistent`). The file is replaced atomically, with mode 0600; one gateway
  process owns it.
- **At start** the voices are read back before the first request: `GET /v1/voices`, reuse in `/v1/audio`, ownership and
  a replayed `Idempotency-Key` behave as before the restart. A voice whose backend is gone stays in the file and is
  refused as any other backend the key may not use, until the backend is back. A file that is not valid stops the
  gateway from starting, as the management overlay does, rather than being overwritten by the next new voice.
- **What is not kept.** A voice still being made (or waiting for the provider's verification) when the gateway stops is
  lost to it, and is made again by asking again. A voice that cannot be written (a full disk) works until the restart;
  `voice_not_saved` is logged as an error and counted in `gateway_voices_saved_total{result="failed"}`.

Generation tasks, adapter state and monitors stay process-local: a durable worker or store must still persist them.
Upstream voice/consent deletion and revocation remain upstream account
management operations; the current gateway exposes creation, observation,
listing and reuse. Transcription (speech-to-text) is its own modality, described in
[the transcription design](transcription.md). Real-time speech streaming, voice conversion,
multi-speaker dialogue and professional voice training are separate operations
that this implementation does not define.

## Verification

The automated suite exercises strict validation, REST/MCP parity, binary/hex/URL
delivery, WAV headers, multipart upload ordering, verification state, account
affinity, isolation between keys, idempotency, cached reads, failures that do not
repeat generation, capability routing, cost estimates and budget settlement. Voices are kept across two app instances
on one state file (`tests/test_voice_store.py`): reuse, ownership, replays, a voice still being made, an unwritable and
an invalid file. Word timings run against both providers' documented answers (`tests/test_speech_timestamps.py`).
Provider tests use mocked HTTP responses derived from the documented contracts;
they do not establish production account eligibility or audio quality. The live
speech smoke path can exercise configured credentials without creating a clone.
