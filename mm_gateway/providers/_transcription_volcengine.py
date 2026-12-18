"""Volcengine speech-to-text two ways: Doubao Speech's file recognition, and Seed models on Ark asked to transcribe.

**Doubao Speech** (``openspeech.bytedance.com``; BytePlus: ``voice.ap-southeast-1.bytepluses.com``) is a separate
product with its own key (``X-Api-Key`` from the Doubao Speech console, or the older console's app key and access
key): the backend's ``extra.speech_api_key`` (or ``speech_app_key`` with ``speech_access_key``), or the key of a
transcription-only backend. Its model ids are its resource ids. ``volc.seedasr.auc`` (2.0) and ``volc.bigasr.auc``
(1.0, historical) queue a recording read from a URL (up to 5 hours, 512 MB; ``/submit`` then ``/query`` with the same
request id, status in the ``X-Api-Status-Code`` header); ``volc.bigasr.auc_turbo`` (flash, no longer offered to new
users) answers at once and also takes base64 (up to 2 hours, 100 MB). Utterances come timed, words too, with speakers
on request; hotwords and context steer the Chinese-English model only. Prices are in CNY only.

**Ark** (the provider's Ark key) has no transcription model: Seed 2.x models understand audio and transcribe when
asked (``/chat/completions`` with an ``input_audio`` part of up to 25 MB and 120 minutes, MP3, WAV, AAC or M4A). The
gateway asks for a JSON transcript; segment times, speakers, context and key terms are instructions.
"""

from __future__ import annotations

import base64
import json
import uuid
from typing import Any
from urllib.parse import urlsplit

from mm_gateway.providers._transcription import (
    Piece, TranscriptionFailure, TranscriptionJob, TranscriptionTaskMixin, prompted_instructions,
    prompted_transcript, read_recording, transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

SPEECH_MODELS = ("volc.seedasr.auc", "volc.bigasr.auc", "volc.bigasr.auc_turbo")
ARK_MODELS = ("doubao-seed-2-2-turbo-261215", "doubao-seed-2-1-lite-260915", "doubao-seed-2-0-lite-260428",
              "doubao-seed-2-0-mini-260428")
_SPEECH_BASE = "https://openspeech.bytedance.com"
_ARK_BASE = "https://ark.cn-beijing.volces.com/api/v3"
_FLASH_BYTES = 100 * 1024 * 1024
_ARK_BYTES = 25 * 1024 * 1024
_ARK_SECONDS = 120 * 60
_ARK_FORMATS = {"mp3", "wav", "aac", "m4a"}
# Containers Doubao Speech names (Ogg and Opus carry Opus).
_SPEECH_FORMATS = {"wav": "wav", "mp3": "mp3", "ogg": "ogg", "opus": "ogg", "aac": "aac", "m4a": "m4a", "amr": "amr",
                   "spx": "spx", "pcm": "pcm"}
_DONE, _SILENT, _WAITING = "20000000", "20000003", ("20000001", "20000002")
# The locale Doubao Speech recognizes a language in.
_LOCALES = dict(item.split("=") for item in (
    "en=en-US zh=zh-CN yue=yue-CN ja=ja-JP id=id-ID es=es-MX pt=pt-BR de=de-DE fr=fr-FR ko=ko-KR fil=fil-PH "
    "tl=fil-PH ms=ms-MY th=th-TH ar=ar-SA it=it-IT bn=bn-BD el=el-GR nl=nl-NL ru=ru-RU tr=tr-TR vi=vi-VN pl=pl-PL "
    "ro=ro-RO uk=uk-UA az=az-AZ bg=bg-BG cs=cs-CZ da=da-DK fi=fi-FI hi=hi-IN hu=hu-HU kk=kk-KZ km=km-KH my=my-MM "
    "no=no-NO nb=no-NO pa=pa-PK sv=sv-SE sw=sw-KE ur=ur-PK sk=sk-SK sl=sl-SI hr=hr-HR sr=sr-RS lt=lt-LT lv=lv-LV "
    "et=et-EE fa=fa-IR af=af-ZA is=is-IS sq=sq-AL ca=ca-ES ceb=ceb-PH ga=ga-IE jv=jv-ID uz=uz-UZ"
).split())


def _locale(language: str) -> str | None:
    base, _, region = language.partition("-")
    if region:
        return f"{base.lower()}-{region.upper()}"
    return _LOCALES.get(base.lower())


def _speech_format(request: UnifiedTranscriptionRequest) -> str | None:
    """The container Doubao Speech is told: the inline recording's, else the URL's file extension."""
    extension = RECORDING_EXTENSIONS.get(request.audio_mime or "") if request.inline else \
        urlsplit(request.audio_uri).path.rsplit(".", 1)[-1].lower() if "." in urlsplit(request.audio_uri).path \
        else None
    return _SPEECH_FORMATS.get(extension or "")


def _chinese(language: str | None) -> bool:
    return language is None or language.split("-", 1)[0].lower() in ("zh", "cmn")


class VolcengineTranscriptionMixin(TranscriptionTaskMixin):
    # Every model; each backend serves those its credential reaches (``_volcengine_transcription_models``).
    transcription_models = [*SPEECH_MODELS, *ARK_MODELS]

    def _transcription_headers(self) -> dict[str, str]:
        # Each call names its own credential: the Ark key must never reach Doubao Speech, nor its key Ark.
        return {}

    def _doubao_auth(self) -> dict[str, str] | None:
        """Doubao Speech's credential: its single API key, or the older console's app key and access key."""
        extra = self.backend.extra
        own = self.backend.api_key if extra.get("transcription_only") else None
        app_key = extra.get("speech_app_key")
        access_key = extra.get("speech_access_key") or (own if app_key else None)
        if app_key and access_key:
            return {"X-Api-App-Key": app_key, "X-Api-Access-Key": access_key}
        key = extra.get("speech_api_key") or own
        return {"X-Api-Key": key} if key else None

    def _volcengine_transcription_models(self) -> list[str]:
        """Doubao Speech's models with its credential; Ark's when the backend's key is an Ark key."""
        speech = list(SPEECH_MODELS) if self._doubao_auth() else []
        return speech if self.backend.extra.get("transcription_only") else [*speech, *ARK_MODELS]

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        if model in ARK_MODELS or model not in SPEECH_MODELS and not model.startswith("volc."):
            if p.timestamps == "word":
                return "This model times segments, not words."
            if request.audio_mime and RECORDING_EXTENSIONS.get(request.audio_mime) not in _ARK_FORMATS:
                return "This model takes MP3, WAV, AAC or M4A recordings."
            if request.audio_bytes is not None and request.audio_bytes > _ARK_BYTES:
                return "This model takes recordings of up to 25 MB."
            if request.audio_seconds is not None and request.audio_seconds > _ARK_SECONDS:
                return "This model takes recordings of up to 120 minutes."
            return None
        if self._doubao_auth() is None:
            return "Doubao Speech needs its own API key on this backend."
        flash = model.endswith("_turbo")
        if request.inline and not flash:
            return "This model reads the recording from its URL."
        if _speech_format(request) is None:
            return "This model needs the recording's format: a WAV, MP3, Ogg, AAC, M4A, AMR or Speex file " \
                   "(a URL ending in its extension)."
        if p.max_speakers is not None:
            return "This model takes no speaker count."
        if p.language and _locale(p.language) is None:
            return "This model does not recognize the requested language."
        if (p.keyterms or p.prompt) and not _chinese(p.language):
            return "This model takes key terms and context for Chinese and English speech only."
        if p.diarization and not _chinese(p.language):
            return "This model labels speakers in Chinese and English speech only."
        if p.prompt is not None and len(p.prompt) > 2000:
            return "This model takes context of up to 2,000 characters."
        if p.keyterms and len(p.keyterms) > 5000:
            return "This model takes up to 5,000 key terms."
        limit = _FLASH_BYTES if flash else 512 * 1024 * 1024
        if request.audio_bytes is not None and request.audio_bytes > limit:
            return "The recording is larger than this model takes."
        if request.audio_seconds is not None and request.audio_seconds > (2 if flash else 5) * 3600:
            return "The recording is longer than this model takes."
        return None

    # -- Doubao Speech -------------------------------------------------------- #

    def _doubao_base(self) -> str:
        extra = self.backend.extra
        base = extra.get("transcription_base_url") or (self.backend.base_url if extra.get("transcription_only")
                                                        else None)
        return (base or _SPEECH_BASE).rstrip("/")

    def _doubao_headers(self, request: UnifiedTranscriptionRequest, request_id: str) -> dict[str, str]:
        return {**(self._doubao_auth() or {}), "X-Api-Resource-Id": request.model, "X-Api-Request-Id": request_id,
                "X-Api-Sequence": "-1"}

    def _doubao_body(self, request: UnifiedTranscriptionRequest) -> dict[str, Any]:
        p = request.parameters
        audio: dict[str, Any] = {"format": _speech_format(request)}
        if audio["format"] == "ogg":
            audio["codec"] = "opus"
        if request.inline:
            audio["data"] = request.audio_uri.partition(",")[2]
        else:
            audio["url"] = request.audio_uri
        if p.language:
            audio["language"] = _locale(p.language)
        options: dict[str, Any] = {"model_name": "bigmodel", "enable_itn": True, "enable_punc": True,
                                   "show_utterances": True}
        if p.diarization:
            options["enable_speaker_info"] = True
        if p.keyterms or p.prompt:
            context: dict[str, Any] = {}
            if p.keyterms:
                context["hotwords"] = [{"word": term} for term in p.keyterms]
            if p.prompt:
                context["context_type"] = "dialog_ctx"
                context["context_data"] = [{"text": p.prompt}]
            options["corpus"] = {"context": json.dumps(context, ensure_ascii=False)}
        elif not p.language and request.model == "volc.seedasr.auc":
            # Without a language the model hears Chinese (with dialects) and English; this detects any of its own.
            options["enable_auto_lang"] = True
        return {"user": {"uid": "mm-gateway"}, "audio": audio, "request": options}

    def _doubao_result(self, request: UnifiedTranscriptionRequest, body: dict[str, Any]):
        result = body.get("result")
        if isinstance(result, list):
            result = result[0] if result else {}
        result = result if isinstance(result, dict) else {}
        segments, words = [], []
        for utterance in result.get("utterances") or []:
            if not isinstance(utterance, dict):
                continue
            speaker = (utterance.get("additions") or {}).get("speaker")
            start, end = utterance.get("start_time"), utterance.get("end_time")
            segments.append(Piece(text=str(utterance.get("text") or ""), speaker=speaker,
                                  start=start / 1000 if isinstance(start, (int, float)) else None,
                                  end=end / 1000 if isinstance(end, (int, float)) else None))
            for word in utterance.get("words") or []:
                if isinstance(word, dict):
                    w_start, w_end = word.get("start_time"), word.get("end_time")
                    words.append(Piece(text=str(word.get("text") or ""), speaker=speaker,
                                       start=w_start / 1000 if isinstance(w_start, (int, float)) else None,
                                       end=w_end / 1000 if isinstance(w_end, (int, float)) else None))
        milliseconds = (body.get("audio_info") or {}).get("duration")
        duration = milliseconds / 1000 if isinstance(milliseconds, (int, float)) else request.audio_seconds
        output = transcript(request, text=str(result.get("text") or ""), language=request.parameters.language,
                            duration=duration, segments=segments, words=words)
        return output, TranscriptionUsage(input_duration_seconds=duration)

    @staticmethod
    def _status(response) -> str:
        return response.headers.get("x-api-status-code", "")

    async def _doubao_transcribe(self, request: UnifiedTranscriptionRequest):
        request_id = str(uuid.uuid4())
        headers = self._doubao_headers(request, request_id)
        body = self._doubao_body(request)
        if request.model.endswith("_turbo"):
            response = await self._transcription_call("POST", "/api/v3/auc/bigmodel/recognize/flash",
                                                      base=self._doubao_base(), headers=headers, json=body)
            status = self._status(response)
            if status not in (_DONE, _SILENT):
                raise TranscriptionFailure("The provider could not transcribe the recording.")
            return self._doubao_result(request, response.json() if response.content else {})
        response = await self._transcription_call("POST", "/api/v3/auc/bigmodel/submit", base=self._doubao_base(),
                                                  headers=headers, json=body)
        if self._status(response) != _DONE:
            raise TranscriptionFailure("The provider did not accept the recording.")
        return TranscriptionJob(job_id=request_id)

    async def _poll_transcription(self, request: UnifiedTranscriptionRequest, job: TranscriptionJob):
        response = await self._transcription_call("POST", "/api/v3/auc/bigmodel/query", base=self._doubao_base(),
                                                  headers=self._doubao_headers(request, job.job_id), json={})
        status = self._status(response)
        if status in _WAITING:
            return None
        if status not in (_DONE, _SILENT):
            raise TranscriptionFailure("The provider could not transcribe the recording.")
        return self._doubao_result(request, response.json() if response.content else {})

    # -- Ark ------------------------------------------------------------------ #

    async def _ark_transcribe(self, request: UnifiedTranscriptionRequest):
        recording = await read_recording(request, max_bytes=_ARK_BYTES, limit_label="25 MB",
                                         proxy_url=self.backend.extra.get("outbound_proxy"))
        extension = RECORDING_EXTENSIONS.get(recording.mime)
        if extension not in _ARK_FORMATS:
            raise TranscriptionFailure("This model takes MP3, WAV, AAC or M4A recordings.")
        body = {
            "model": request.model,
            "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "input_audio",
                 "input_audio": {"data": base64.b64encode(recording.blob).decode(), "format": extension}},
                {"type": "text", "text": prompted_instructions(request, shape=True)},
            ]}],
        }
        result = (await self._transcription_call("POST", "chat/completions", base=self.backend.base_url or _ARK_BASE,
                                                 headers={"Authorization": f"Bearer {self.backend.api_key}"},
                                                 json=body)).json()
        choices = result.get("choices") or [{}]
        content = ((choices[0] or {}).get("message") or {}).get("content")
        segments, language = prompted_transcript(content if isinstance(content, str) else None)
        usage_body = result.get("usage") or {}
        duration = self._recording_seconds(request, recording)
        text = ("\n" if request.parameters.diarization else " ").join(
            s.text.strip() for s in segments if s.text.strip())
        output = transcript(request, text=text, language=language, duration=duration, segments=segments)
        return output, TranscriptionUsage(input_duration_seconds=duration,
                                          input_tokens=usage_body.get("prompt_tokens"),
                                          output_tokens=usage_body.get("completion_tokens"),
                                          total_tokens=usage_body.get("total_tokens"))

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        if request.model in SPEECH_MODELS or request.model.startswith("volc."):
            return await self._doubao_transcribe(request)
        return await self._ark_transcribe(request)
