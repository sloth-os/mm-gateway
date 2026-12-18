"""Model Studio (DashScope) speech recognition, with the account's API key (Beijing, Singapore or a workspace host).

Short recordings (up to 5 minutes) go to ``/services/aigc/multimodal-generation/generation`` in one call:
Qwen-Audio 3.x ASR (``qwen-audio-3.1-asr-flash`` labels speakers; context messages and instant hotwords steer it),
Fun-ASR-Flash, and Qwen3-ASR-Flash (text only, retiring on 2027-03-01). The gateway reads the call's event stream
(``X-DashScope-SSE``) to keep every finished sentence with its timed words; a non-streaming answer holds only the last
one. Long recordings (up to 12 hours, 2 GB) are queued: ``/services/audio/asr/transcription`` (``X-DashScope-Async``),
then ``/tasks/{id}`` until the task ends, then the result file it links (24 hours) — Qwen-Audio 3.x FileTrans,
Fun-ASR, Paraformer v2 (Beijing) and Qwen3-ASR-Flash FileTrans (retiring). Queued models read a public URL: an inline
recording is first put in Model Studio's temporary storage (``oss://``, 48 hours, Beijing and Singapore).
"""

from __future__ import annotations

import base64
import json
import uuid
from typing import Any
from urllib.parse import urlsplit

import httpx

from mm_gateway.providers._http import proxy_kwargs
from mm_gateway.providers._transcription import (
    MAX_RECORDING_BYTES, Piece, TranscriptionFailure, TranscriptionJob, TranscriptionTaskMixin, read_recording,
    transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

_API = "https://dashscope.aliyuncs.com/api/v1"
_SYNC = {"qwen-audio-3.1-asr-flash", "qwen-audio-3.0-asr-flash", "fun-asr-flash-2026-06-15", "qwen3-asr-flash"}
_QUEUED = {"qwen-audio-3.1-asr-flash-filetrans", "qwen-audio-3.0-asr-flash-filetrans", "fun-asr", "paraformer-v2",
           "paraformer-8k-v2", "qwen3-asr-flash-filetrans"}
_QWEN3 = {"qwen3-asr-flash", "qwen3-asr-flash-filetrans"}
_PARAFORMER = {"paraformer-v2", "paraformer-8k-v2"}
_DIARIZE = {"qwen-audio-3.1-asr-flash", *(_QUEUED - _QWEN3)}
# Inline hotwords (a term and its weight) and context messages (400 characters each, five at most).
_HOTWORDS = {"qwen-audio-3.1-asr-flash", "qwen-audio-3.0-asr-flash", "qwen-audio-3.1-asr-flash-filetrans",
             "qwen-audio-3.0-asr-flash-filetrans", "fun-asr"}
_CONTEXT = {"qwen-audio-3.1-asr-flash", "qwen-audio-3.0-asr-flash", "qwen-audio-3.1-asr-flash-filetrans",
            "qwen-audio-3.0-asr-flash-filetrans", "qwen3-asr-flash"}
_CONTEXT_CHARS = 400
_MAX_HOTWORDS = 2000
_HOTWORD_WEIGHT = 4
_SYNC_SECONDS = 5 * 60
_QUEUED_SECONDS = 12 * 3600
_SYNC_BYTES = 100 * 1024 * 1024
_QWEN3_BYTES = 10 * 1024 * 1024
_FORMATS = {"aac", "amr", "avi", "flac", "flv", "m4a", "mkv", "mov", "mp3", "mp4", "mpeg", "ogg", "opus", "wav",
            "webm", "wma", "wmv"}
_QWEN3_FORMATS = (_FORMATS - {"m4a", "mov", "mp4"}) | {"aiff"}
_PARAFORMER_LANGUAGES = {"zh", "en", "ja", "yue", "ko", "de", "fr", "ru"}


def _context_messages(prompt: str) -> list[str]:
    return [prompt[i:i + _CONTEXT_CHARS] for i in range(0, len(prompt), _CONTEXT_CHARS)]


def _ms(value: Any) -> float | None:
    return value / 1000 if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _is_latin(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _words(items: list[Any]) -> list[Piece]:
    """A sentence's words. Qwen-Audio writes the space before a word into it (``" send"``) and splits some words
    (``"Kel"``, ``"ira"``): a piece that starts without a space continues the word before it. Other models' words
    stand alone."""
    raw = [w for w in items or [] if isinstance(w, dict)]
    spaced = any(str(w.get("text") or "").startswith(" ") for w in raw)
    words: list[Piece] = []
    for w in raw:
        text = f"{w.get('text') or ''}{w.get('punctuation') or ''}"
        if not text.strip():
            continue
        piece = Piece(text=text.strip(), start=_ms(w.get("begin_time")), end=_ms(w.get("end_time")),
                      speaker=w.get("speaker_id"))
        if spaced and words and not text[0].isspace() and _is_latin(text[0]) and _is_latin(words[-1].text[-1]):
            words[-1].text += piece.text
            words[-1].end = piece.end
            continue
        words.append(piece)
    return words


def _sentences(items: list[Any]) -> tuple[list[Piece], list[Piece]]:
    segments: list[Piece] = []
    words: list[Piece] = []
    for s in items or []:
        if not isinstance(s, dict):
            continue
        sentence_words = _words(s.get("words"))
        speaker = s.get("speaker_id")
        if speaker is None and sentence_words:
            speaker = sentence_words[0].speaker
        for word in sentence_words:
            word.speaker = word.speaker if word.speaker is not None else speaker
        segments.append(Piece(text=str(s.get("text") or ""), start=_ms(s.get("begin_time")),
                              end=_ms(s.get("end_time")), speaker=speaker))
        words.extend(sentence_words)
    return segments, words


class DashScopeTranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = ["qwen-audio-3.1-asr-flash", "qwen-audio-3.1-asr-flash-filetrans",
                            "qwen-audio-3.0-asr-flash", "qwen-audio-3.0-asr-flash-filetrans", "fun-asr",
                            "fun-asr-flash-2026-06-15", "paraformer-v2", "paraformer-8k-v2", "qwen3-asr-flash",
                            "qwen3-asr-flash-filetrans"]
    transcription_base = _API
    # A queued task is read every poll (DashScope allows 20 queries a second an account).
    transcription_job_timeout = 13 * 3600.0

    def _transcription_base(self) -> str:
        base = super()._transcription_base().rstrip("/")
        # Endpoints are "{host}/api/v1" (a regional or workspace domain); a bare host names only the domain.
        return base if urlsplit(base).path not in ("", "/") else f"{base}/api/v1"

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        queued = model in _QUEUED
        if (p.diarization or p.max_speakers is not None) and model not in _DIARIZE:
            return "This model does not label speakers."
        if p.max_speakers is not None and (not queued or p.max_speakers < 2):
            return "This model takes a speaker count of 2 to 100, for queued recordings only." if queued \
                else "This model takes no speaker count."
        if p.diarization and p.language and not queued:
            return "This model ignores the language when it labels speakers."
        if p.timestamps and model == "qwen3-asr-flash":
            return "This model returns text only."
        if p.prompt is not None:
            if model not in _CONTEXT:
                return "This model takes no prompt."
            if len(_context_messages(p.prompt)) > 5:
                return "This model takes a prompt of up to 2,000 characters."
        if p.keyterms is not None:
            if model not in _HOTWORDS:
                return "This model takes no key terms."
            if len(p.keyterms) > _MAX_HOTWORDS:
                return "This model takes up to 2,000 key terms."
        if p.language and model in _PARAFORMER and p.language.split("-", 1)[0].lower() not in _PARAFORMER_LANGUAGES:
            return "This model recognizes Chinese, English, Japanese, Cantonese, Korean, German, French and Russian."
        formats = _QWEN3_FORMATS if model in _QWEN3 else _FORMATS
        if request.audio_mime and RECORDING_EXTENSIONS.get(request.audio_mime) not in formats:
            return "This model does not take recordings in this format."
        seconds = request.audio_seconds
        if seconds is not None and seconds > (_QUEUED_SECONDS if queued else _SYNC_SECONDS):
            return "This model takes recordings of up to 12 hours." if queued \
                else "This model takes recordings of up to 5 minutes; use a FileTrans model for longer ones."
        if model == "qwen3-asr-flash" and request.audio_bytes is not None and request.audio_bytes > _QWEN3_BYTES:
            return "This model takes recordings of up to 10 MB."
        return None

    # -- short recordings: one call --------------------------------------- #

    def _sync_body(self, request: UnifiedTranscriptionRequest, data_uri: str, extension: str) -> dict[str, Any]:
        p = request.parameters
        if request.model in _QWEN3:
            messages: list[dict[str, Any]] = []
            if p.prompt:
                messages.append({"role": "system", "content": [{"text": p.prompt}]})
            messages.append({"role": "user", "content": [{"audio": data_uri}]})
            options: dict[str, Any] = {"enable_itn": True}
            if p.language:
                options["language"] = p.language.split("-", 1)[0].lower()
            return {"model": request.model, "input": {"messages": messages}, "parameters": {"asr_options": options}}
        messages = [{"role": "user", "content": [{"type": "input_text", "text": chunk}]}
                    for chunk in _context_messages(p.prompt or "")]
        messages.append({"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data_uri}}]})
        parameters: dict[str, Any] = {"format": extension}
        if p.language:
            parameters["language_hints"] = [p.language.split("-", 1)[0].lower()]
        if p.keyterms:
            parameters["vocabulary"] = {term: _HOTWORD_WEIGHT for term in p.keyterms}
        if p.diarization:
            parameters["speaker_diarization_enabled"] = True
        return {"model": request.model, "input": {"messages": messages}, "parameters": parameters}

    async def _transcribe_now(self, request: UnifiedTranscriptionRequest):
        limit = _QWEN3_BYTES if request.model in _QWEN3 else _SYNC_BYTES
        recording = await read_recording(request, max_bytes=limit, limit_label=f"{limit // (1024 * 1024)} MB",
                                         proxy_url=self.backend.extra.get("outbound_proxy"))
        extension = RECORDING_EXTENSIONS.get(recording.mime)
        if extension not in (_QWEN3_FORMATS if request.model in _QWEN3 else _FORMATS):
            raise TranscriptionFailure("This model does not take recordings in this format.")
        if recording.seconds is not None and recording.seconds > _SYNC_SECONDS:
            raise TranscriptionFailure("The recording is longer than this model's 5 minutes.")
        mime = "audio/mpeg" if extension == "mp3" else recording.mime
        data_uri = f"data:{mime};base64,{base64.b64encode(recording.blob).decode()}"
        body = self._sync_body(request, data_uri, extension)
        if request.model in _QWEN3:
            result = (await self._transcription_call("POST", "services/aigc/multimodal-generation/generation",
                                                     json=body)).json()
            choices = (result.get("output") or {}).get("choices") or [{}]
            content = ((choices[0] or {}).get("message") or {}).get("content") or [{}]
            text = "".join(str(item.get("text") or "") for item in content if isinstance(item, dict))
            language = next((a.get("language") for item in content if isinstance(item, dict)
                             for a in item.get("annotations") or [] if isinstance(a, dict) and a.get("language")),
                            None)
            usage_body = result.get("usage") or {}
            duration = usage_body.get("seconds") or self._recording_seconds(request, recording)
            return (transcript(request, text=text, language=language, duration=duration),
                    TranscriptionUsage(input_duration_seconds=duration))
        # The event stream carries every sentence as it ends; the last event has the whole text and the usage.
        response = await self._transcription_call("POST", "services/aigc/multimodal-generation/generation",
                                                  json=body, headers={"X-DashScope-SSE": "enable"})
        finished: dict[Any, dict[str, Any]] = {}
        listed: list[Any] = []
        text, usage_body = None, {}
        for line in response.text.splitlines():
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:])
            output = event.get("output") or {}
            sentence = output.get("sentence")
            if isinstance(sentence, dict) and sentence.get("sentence_end"):
                finished[sentence.get("sentence_id", len(finished))] = sentence
            if output.get("sentences"):
                listed = output["sentences"]
            if output.get("text") is not None:
                text = output["text"]
            if event.get("usage"):
                usage_body = event["usage"]
        segments, words = _sentences(listed or list(finished.values()))
        duration = usage_body.get("duration") or self._recording_seconds(request, recording)
        usage = TranscriptionUsage(input_duration_seconds=duration, input_tokens=usage_body.get("input_tokens"),
                                   output_tokens=usage_body.get("output_tokens"),
                                   total_tokens=usage_body.get("total_tokens"))
        return transcript(request, text=text, language=request.parameters.language, duration=duration,
                          segments=segments, words=words), usage

    # -- long recordings: queued ------------------------------------------ #

    async def _temporary_url(self, request: UnifiedTranscriptionRequest) -> str:
        """An inline recording put in Model Studio's temporary storage: an ``oss://`` URL valid for 48 hours."""
        recording = await read_recording(request, max_bytes=MAX_RECORDING_BYTES,
                                         proxy_url=self.backend.extra.get("outbound_proxy"))
        policy = (await self._transcription_call("GET", "uploads", params={"action": "getPolicy",
                                                                            "model": request.model})).json()
        policy = policy.get("data") or {}
        if not policy.get("upload_host") or not policy.get("upload_dir"):
            raise TranscriptionFailure("The provider gave no storage for the recording.")
        key = f"{policy['upload_dir']}/{uuid.uuid4().hex}.{recording.extension}"
        fields = {"OSSAccessKeyId": policy.get("oss_access_key_id"), "Signature": policy.get("signature"),
                  "policy": policy.get("policy"), "x-oss-object-acl": policy.get("x_oss_object_acl"),
                  "x-oss-forbid-overwrite": policy.get("x_oss_forbid_overwrite"), "key": key,
                  "success_action_status": "200"}
        files = {name: (None, str(value)) for name, value in fields.items() if value is not None}
        files["file"] = (key.rsplit("/", 1)[-1], recording.blob, recording.mime)
        try:
            async with httpx.AsyncClient(timeout=300, **proxy_kwargs(self.backend.extra.get("outbound_proxy"))) \
                    as client:
                uploaded = await client.post(policy["upload_host"], files=files)
        except httpx.HTTPError as exc:
            raise TranscriptionFailure("The recording could not be uploaded to the provider.") from exc
        if uploaded.status_code >= 300:
            raise TranscriptionFailure("The recording could not be uploaded to the provider.")
        return f"oss://{key}"

    async def _submit(self, request: UnifiedTranscriptionRequest) -> TranscriptionJob:
        p = request.parameters
        headers = {"X-DashScope-Async": "enable"}
        if request.inline:
            url = await self._temporary_url(request)
            headers["X-DashScope-OssResourceResolve"] = "enable"
        else:
            url = request.audio_uri
        if request.model in _QWEN3:
            parameters: dict[str, Any] = {"enable_itn": True, "enable_words": True, "channel_id": [0]}
            if p.language:
                parameters["language"] = p.language.split("-", 1)[0].lower()
            body = {"model": request.model, "input": {"file_url": url}, "parameters": parameters}
        else:
            parameters = {"channel_id": [0]}
            if p.language:
                parameters["language_hints"] = [p.language.split("-", 1)[0].lower()]
            if p.diarization:
                parameters["diarization_enabled"] = True
                if p.max_speakers is not None:
                    parameters["speaker_count"] = p.max_speakers
            if p.keyterms:
                parameters["vocabulary"] = {term: _HOTWORD_WEIGHT for term in p.keyterms}
            if request.model in _PARAFORMER:
                parameters["timestamp_alignment_enabled"] = True
            inputs: dict[str, Any] = {"file_urls": [url]}
            if p.prompt:
                inputs["context"] = p.prompt
            body = {"model": request.model, "input": inputs, "parameters": parameters}
        result = (await self._transcription_call("POST", "services/audio/asr/transcription", json=body,
                                                 headers=headers)).json()
        task_id = (result.get("output") or {}).get("task_id")
        if not task_id:
            raise TranscriptionFailure("The provider did not accept the recording.")
        return TranscriptionJob(job_id=task_id)

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        if request.model in _QUEUED:
            return await self._submit(request)
        return await self._transcribe_now(request)

    async def _poll_transcription(self, request: UnifiedTranscriptionRequest, job: TranscriptionJob):
        result = (await self._transcription_call("GET", f"tasks/{job.job_id}")).json()
        output = result.get("output") or {}
        status = output.get("task_status")
        if status in ("PENDING", "RUNNING", None):
            return None
        if status != "SUCCEEDED":
            raise TranscriptionFailure("The provider could not transcribe the recording.")
        if isinstance(output.get("result"), dict):
            link = output["result"].get("transcription_url")
        else:
            subtask = next((item for item in output.get("results") or [] if isinstance(item, dict)), {})
            if subtask.get("subtask_status") not in (None, "SUCCEEDED"):
                raise TranscriptionFailure("The provider could not transcribe the recording.")
            link = subtask.get("transcription_url")
        if not link:
            raise TranscriptionFailure("The provider returned no transcript.")
        # The result file is a signed link: read it without the account's key.
        async with httpx.AsyncClient(timeout=120, **proxy_kwargs(self.backend.extra.get("outbound_proxy"))) \
                as client:
            response = await client.get(link)
        if response.status_code >= 400:
            raise TranscriptionFailure("The provider's transcript could not be read.")
        data = response.json()
        transcripts = [t for t in data.get("transcripts") or [] if isinstance(t, dict)]
        first = transcripts[0] if transcripts else {}
        segments, words = _sentences(first.get("sentences"))
        language = next((s.get("language") for s in first.get("sentences") or [] if isinstance(s, dict)
                         and s.get("language")), request.parameters.language)
        properties = data.get("properties") or {}
        duration = _ms(properties.get("original_duration_in_milliseconds")) \
            or _ms(first.get("content_duration_in_milliseconds")) or (result.get("usage") or {}).get("seconds") \
            or request.audio_seconds
        text = "\n".join(str(t.get("text") or "").strip() for t in transcripts if t.get("text"))
        return (transcript(request, text=text, language=language, duration=duration, segments=segments, words=words),
                TranscriptionUsage(input_duration_seconds=duration))
