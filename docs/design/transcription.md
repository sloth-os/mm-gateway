# Provider-neutral transcription (speech-to-text)

Research checked against every provider's official documentation on 2026-12-17. Transcription is its own
modality, `transcription`: a recording in, its transcript out. It has its own models (`GET
/v1/models?modality=transcription`), limits, prices, routing profile and key defaults
(`default_transcription_backend`, `default_transcription_tag`).

## Contract

`POST /v1/transcriptions` takes the strict `{model, input, parameters, routing, metadata}` envelope and returns a
202 `trn_...` task; `GET /v1/transcriptions/{id}` reads it, and `POST /v1/transcriptions/estimate` plans it
without a provider call. MCP adds `create_transcription` and `get_transcription`, and `estimate_cost` takes
`modality: "transcription"`.

```json
{
  "model": "gateway-transcription-pro",
  "input": [{"type": "audio", "uri": "https://cdn.example/calls/0142.mp3", "duration_seconds": 312.4}],
  "parameters": {"language": "en", "timestamps": "segment", "diarization": true, "max_speakers": 2,
                 "keyterms": ["Contoso"], "prompt": "A support call about a late delivery."}
}
```

`input` is exactly one recording: an HTTP(S) URL, or a base64 audio (or video) data URI of up to 100 MiB. Its
optional `duration_seconds` is the client's statement of its length; the gateway measures inline WAV, MP3 (Xing,
VBRI or constant bitrate), FLAC, Ogg (Opus, Vorbis) and MP4/M4A/MOV recordings itself. Every parameter is optional:

| Parameter | Meaning |
|---|---|
| `language` | The spoken language (`en`, `zh`, `pt-BR`); omitted, the model detects it. Adapters write it as their provider names it (OpenAI ISO 639-1 or `zh-tw`, Azure and Doubao locales, Gemini BCP-47 with `cmn-Hans-CN` for Chinese). |
| `prompt` | Context for the transcript: topic, names and spelling, style. |
| `keyterms` | Up to 100 words or phrases to recognize (key terms, keywords, hotwords, phrase list, custom vocabulary). |
| `timestamps` | `segment`: timed segments; `word`: timed segments and words. |
| `diarization` | Label each segment (and word) with its speaker. |
| `max_speakers` | The most speakers to tell apart (with `diarization`). |

A succeeded task has one output: `text` (the whole transcript), `language` (ISO 639-1 where one exists, kept with a
region when the provider gives a locale), `duration_seconds`, and, as asked, `segments` and `words`, each with
`start_seconds`, `end_seconds`, `speaker` and, for words, `confidence` where the provider reports it. Speakers are
`speaker_0`, `speaker_1`, ... in the order they first speak, whatever the provider calls them (`A`, `spk:0`, `S1`,
`speaker:0`, `1`). Where a provider returns only timed words (xAI, ElevenLabs, Gemini), the gateway groups them into
sentences at sentence-ending punctuation and changes of speaker. `usage` carries `input_duration_seconds` (what the
providers bill), and tokens where the provider reports them.

Every requested control must fit the selected model: a model documented to lack timed words, speaker labels, a
prompt, key terms, a language, the recording's container, length or size is never chosen by auto mode, and a pinned
request for it fails with 422 before any provider call. A failed transcription is never submitted again; its error
is generic unless the gateway wrote it (a recording that could not be downloaded, or exceeds a limit).

## Provider research and mappings

| Adapter | Call | Models (lifecycle) | Notes |
|---|---|---|---|
| OpenAI | `POST /v1/audio/transcriptions`, multipart upload (≤25 MB, no URL) | `gpt-transcribe` (2026-07-28, current); `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` (+`-2025-12-15`), `gpt-4o-transcribe-diarize`, `whisper-1` deprecated 2026-08-26, shut down 2027-02-26; `gpt-4o-mini-transcribe-2025-03-20` shuts down 2027-01-20 | `gpt-transcribe`: `languages[]`, `keywords[]`, prompt, text only. `whisper-1`: `verbose_json` segments and words. Diarize model: `diarized_json` with `chunking_strategy: auto`, no prompt. OpenAI reads the format from the file name. |
| xAI | `POST /v1/stt`, multipart (file last) or `url` (≤500 MB) | `grok-voice-transcribe-2.0` (1.0 retired 2026-10-02) | Words always timed, `diarize`, up to 100 `keyterm`s of 50 characters; no prompt. |
| OpenRouter | `POST /api/v1/audio/transcriptions`, JSON with base64 (≤25 MB) | Any `author/slug` id (dynamic catalogue, pinned only), e.g. `openai/gpt-transcribe`, `x-ai/grok-stt-2.0`, `elevenlabs/scribe-v2` | `verbose_json` for segments, words and speakers; each response's `usage.cost` settles the task. Upstreams time out after 60 s. |
| ElevenLabs | `POST /v1/speech-to-text`, multipart upload or `source_url` | `scribe_v3` (2026-11-09), `scribe_v2`, `scribe_v2_medical`; `scribe_v1` retired 2026-07-09 | ≤5 GB, ≤15 h; `diarize` with `num_speakers` (1–32); up to 1,000 `keyterms` (an add-on); audio-event tags off; words with log-probabilities. |
| Fish Audio | SDK `asr.transcribe`: `POST /v1/asr` (MessagePack, model header; key scope `stt:write`) | `transcribe-2-pro` (2026-12-02), `transcribe-1-pro`; `transcribe-1` deprecated 2026-10-29, retires 2026-12-31 | ≤60 min (Pro); `diarize` with `max_speakers`; words (no punctuation) and speaker turns, which are the segments; up to 128 key terms (2-pro); `<|speaker:N|>` markers are removed. |
| MiniMax | `POST /v1/speech_to_text`, multipart, language in a header (paid accounts) | `asr-1.0` | ≤500 s, ≤50 MB, 20 languages; `verbose_json` labels speakers and times sentences (or words with `timestamp_level: word`); no language in the response. |
| Gemini API | `POST /v1beta/models/{m}:generateContent` with `audioTranscriptionConfig` | `gemini-transcribe-1` (2026-12-10); `gemini-3.5-transcribe` (replaced by it) | ≤8 h (3.5: 1 h); timed words, up to 8 speakers on ≤15 min recordings; up to 1,000 terms of custom vocabulary. ≤20 MB inline, else uploaded to the Files API (deleted after). |
| Vertex AI | SDK `generate_content` on a Gemini model, structured JSON output with `audio_timestamp` | `gemini-3.5-flash-lite`, `gemini-4-hydrogen`, `gemini-3.8-flash` | No transcription model on Vertex: a Gemini model is asked to transcribe. Speakers, prompt and key terms are instructions; no word timestamps; up to two hours (the transcript must fit the output). Token-priced, so unpriced. |
| Azure AI Speech | Fast transcription `POST /speechtotext/transcriptions:transcribe?api-version=2025-10-15`, multipart `audio` + `definition` (or `audioUrl`) | `azure-transcribe`; `azure-llm-speech` (`enhancedMode`, prompt); `mai-transcribe-2.5` (preview), `mai-transcribe-2` | Paid S0 resources; ≤500 MB, ≤5 h; phrases and words timed, 2–35 speakers, phrase list; `profanityFilterMode: None`. The Speech key and region (or the resource's HTTPS endpoint) of the speech backend. |
| Model Studio (DashScope) | Short (≤5 min): `/services/aigc/multimodal-generation/generation`, read as an event stream; long (≤12 h, 2 GB): `/services/audio/asr/transcription` (async) → `/tasks/{id}` → result file | `qwen-audio-3.1-asr-flash`(`-filetrans`) (2026-09-21), `qwen-audio-3.0-asr-flash`(`-filetrans`), `fun-asr`, `fun-asr-flash-2026-06-15`, `paraformer-v2`, `paraformer-8k-v2` (Beijing); `qwen3-asr-flash`(`-filetrans`) deprecated 2026-11-30, retire 2027-03-01 | Context messages and instant hotwords (Qwen-Audio), speaker labels (3.1, FileTrans, Fun-ASR, Paraformer), timed sentences and words. Queued models read a URL: an inline recording goes to Model Studio's 48-hour temporary storage (`oss://`, Beijing and Singapore). |
| Volcengine | Doubao Speech `/api/v3/auc/bigmodel/{submit,query}` and `/recognize/flash` (its own key); Ark `/chat/completions` with `input_audio` (the Ark key) | `volc.seedasr.auc` (2.0), `volc.bigasr.auc` (1.0), `volc.bigasr.auc_turbo` (flash; no new users), BytePlus `volc.seedasr.auc_turbo`; Ark `doubao-seed-2-2-turbo-261215`, `-2-1-lite-260915`, `-2-0-lite-260428`, `-2-0-mini-260428` | Doubao Speech: model ids are resource ids; queued editions read a URL (format from its extension), flash also base64; utterances and words timed; speakers, hotwords and context for Chinese and English. Ark: a Seed model asked for a JSON transcript (≤25 MB, ≤120 min, MP3/WAV/AAC/M4A). Both priced in CNY only. |

Researched and not exposed: Vidu, Stability AI, FLUX, UdioAPI and ACE-Step offer no speech-to-text API. Mureka's
`/v1/song/recognize` and `/v1/song/transcribe` recognize the lyrics of songs, not speech. Real-time (WebSocket)
transcription everywhere, OpenAI's `/v1/audio/translations` (`whisper-1` only, shutting down 2027-02-26), Azure LLM
Speech's translate task, Azure batch transcription (URL-only, slower and cheaper; fast transcription is used),
Google Cloud Speech-to-Text (Chirp 3: a separate API, enablement and client, not Vertex AI) and Doubao Speech's
idle edition (no new users) are separate operations this implementation does not define.

## Routing, prices and settlement

Prices are per second of recording (`price.per_input_second`, `per_request` optional). Built in (USD, checked
2026-12-17): OpenAI `gpt-transcribe` $0.0045/min and `whisper-1` $0.006/min (the token-billed `gpt-4o-*` models at
OpenAI's own per-minute estimates, $0.006 and $0.003); xAI $0.10/h; ElevenLabs Scribe $0.20/h; Fish Audio
`transcribe-2-pro` $0.16/h (its $0.06 launch price ends 2027-01-01) and the 1.x models $0.36/h; MiniMax $0.38/h;
Gemini Transcribe 1 at Google's blended estimate, $0.0032/min; Azure fast transcription and LLM Speech $0.36/h;
Model Studio (International) $0.000035/s for Qwen-Audio 3.0, Fun-ASR and Qwen3-ASR and $0.000012/s for Paraformer v2
(Beijing); OpenRouter's per-second listings. Token-billed models (Qwen-Audio 3.1, Vertex and Ark prompting, Gemini
3.5 Transcribe), CNY-only Doubao Speech, MAI-Transcribe (promotional) and unknown prices stay unpriced until an
operator sets `catalog.models.<id>.price`.

An estimate prices the recording's known length (measured from an inline recording, or the declared
`duration_seconds`); a recording of unknown length is not priced with a made-up one, so cost caps and budgets treat
it as unpriced (declare its length, or enable `budget_allow_unpriced`). A succeeded task is settled at the seconds it
reports it read (`cost_source: usage`), or at the provider's reported cost (OpenRouter; `cost_source: provider`).
ElevenLabs' key-term add-on and Fish Audio's launch price are not in the estimate.

## Operator configuration

Any backend of a provider above transcribes; `audio_only` backends keep every audio service (speech, voices and
transcription), and a backend's explicit `models` allowlist stays authoritative (omit `transcription` to turn it
off). `extra.transcription_model` adds a model id, `extra.transcription_base_url` moves the transcription endpoint
(a residency host, a proxy), and `extra.transcription_only: true` makes a backend serve transcription alone.

```yaml
backends:
  - name: stt
    type: elevenlabs
    api_key: ${ELEVENLABS_API_KEY}
    tags: [stt]
    extra:
      transcription_only: true
      transcription_base_url: https://api.eu.residency.elevenlabs.io
  - name: doubao-speech
    type: volcengine
    api_key: ${DOUBAO_SPEECH_API_KEY}     # Doubao Speech's own key, not the Ark key
    base_url: https://openspeech.bytedance.com
    extra:
      transcription_only: true            # with speech_app_key, api_key is the older console's access key
keys:
  - id: application
    key: ${GATEWAY_API_KEY}
    default_transcription_backend: stt
```

An Ark backend can also carry Doubao Speech's key as `extra.speech_api_key` (or `speech_app_key` and
`speech_access_key`). Azure needs `extra.region` (or the resource's HTTPS endpoint as `base_url`); Vertex uses its
service account. Environment-only deployments take `<PROVIDER>_TRANSCRIPTION_API_KEY`/`_API_KEYS`, `_BASE_URL`,
`_MODEL` and `_OUTBOUND_PROXY` (also spelled `_ASR_*` or `_STT_*`) for OpenAI, xAI, OpenRouter, ElevenLabs, Fish
Audio, Google, Azure (`_REGION`), DashScope, MiniMax and Volcengine (`_APP_KEY` for the older console): a key makes a
transcription-only `<provider>-transcription` backend; without one, the provider's other backends transcribe and the
model and base URL settings reach them. `DEFAULT_TRANSCRIPTION_PROVIDER` selects the default backend.

## Verification

Each adapter is tested against mocked responses shaped like its provider's documented examples: request encoding
(multipart fields and order, MessagePack, JSON, SSE), credentials, uploads (Gemini Files API, Model Studio temporary
storage), queued jobs (submit, poll, result file), preflight refusals, failures that are not repeated, and the
neutral transcript (segments from words, speaker labels, languages, durations). The API tests cover REST and MCP,
idempotency, ownership, capability routing, estimates of known and unknown lengths, budgets and settlement. They do
not establish account eligibility, regional availability or transcription quality.
