"""Azure AI Speech fast transcription: ``POST /speechtotext/transcriptions:transcribe?api-version=2025-10-15``.

One synchronous multipart call (the recording as ``audio``, or ``definition.audioUrl`` for Azure to fetch, plus a JSON
``definition``) with the Speech resource's key (``Ocp-Apim-Subscription-Key``) and its region's host, or the
resource's own endpoint. Paid (S0) resources only. ``azure-transcribe`` is the default model; ``azure-llm-speech``
(``enhancedMode``) also takes a prompt that guides the transcript's form (up to 20,000 characters);
``mai-transcribe-2.5`` and ``mai-transcribe-2`` are Microsoft AI's models (WAV, MP3, FLAC or Ogg-Opus, in fewer
regions). Every model labels speakers (``diarization``, at most 2-35 speakers), takes a phrase list and returns timed
phrases and words; text comes back unmasked (``profanityFilterMode: None``). A language is a locale (``en-US``) for
the Azure models, and is detected when none is given.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit

from mm_gateway.providers._transcription import (
    Piece, TranscriptionFailure, TranscriptionTaskMixin, read_recording, transcript,
)
from mm_gateway.recordings import RECORDING_EXTENSIONS
from mm_gateway.schemas.transcription import TranscriptionUsage, UnifiedTranscriptionRequest

API_VERSION = "2025-10-15"
MAX_BYTES = 500 * 1024 * 1024
MAX_SECONDS = 5 * 3600
MAX_PROMPT_CHARS = 20000
_MAI = {"mai-transcribe-2.5": ("MAI-Transcribe-2.5", 10000), "mai-transcribe-2": ("MAI-Transcribe-2", 200)}
_LLM = "azure-llm-speech"
_FORMATS = {"wav", "mp3", "ogg", "opus", "flac", "wma", "aac", "amr", "webm"}
_MAI_FORMATS = {"wav", "mp3", "flac", "ogg", "opus"}
# The locale Azure transcribes a language in when the request names no region.
_LOCALES = dict(item.split("=") for item in (
    "af=af-ZA am=am-ET ar=ar-SA az=az-AZ bg=bg-BG bn=bn-IN bs=bs-BA ca=ca-ES cs=cs-CZ cy=cy-GB da=da-DK de=de-DE "
    "el=el-GR en=en-US es=es-ES et=et-EE eu=eu-ES fa=fa-IR fi=fi-FI fil=fil-PH fr=fr-FR ga=ga-IE gl=gl-ES gu=gu-IN "
    "he=he-IL hi=hi-IN hr=hr-HR hu=hu-HU hy=hy-AM id=id-ID is=is-IS it=it-IT ja=ja-JP jv=jv-ID ka=ka-GE kk=kk-KZ "
    "km=km-KH kn=kn-IN ko=ko-KR lo=lo-LA lt=lt-LT lv=lv-LV mk=mk-MK ml=ml-IN mn=mn-MN mr=mr-IN ms=ms-MY mt=mt-MT "
    "my=my-MM nb=nb-NO ne=ne-NP nl=nl-NL no=nb-NO pa=pa-IN pl=pl-PL ps=ps-AF pt=pt-BR ro=ro-RO ru=ru-RU si=si-LK "
    "sk=sk-SK sl=sl-SI so=so-SO sq=sq-AL sr=sr-RS sv=sv-SE sw=sw-KE ta=ta-IN te=te-IN th=th-TH tl=fil-PH tr=tr-TR "
    "uk=uk-UA ur=ur-IN uz=uz-UZ vi=vi-VN wuu=wuu-CN yue=yue-CN zh=zh-CN zu=zu-ZA"
).split())


def _locale(language: str) -> str | None:
    base, _, region = language.partition("-")
    if region:
        return f"{base.lower()}-{region.upper() if len(region) == 2 else region}"
    return _LOCALES.get(base.lower())


class AzureTranscriptionMixin(TranscriptionTaskMixin):
    transcription_models = ["azure-transcribe", _LLM, "mai-transcribe-2.5", "mai-transcribe-2"]

    def _transcription_headers(self) -> dict[str, str]:
        return {"Ocp-Apim-Subscription-Key": self.backend.api_key}

    def _transcription_base(self) -> str:
        """The resource's HTTPS endpoint (``transcription_base_url``, or ``base_url`` when it is one), else the
        region's host."""
        extra = self.backend.extra
        for candidate in (extra.get("transcription_base_url"), self.backend.base_url):
            parsed = urlsplit(candidate or "")
            if parsed.scheme == "https" and parsed.hostname:
                return f"https://{parsed.netloc}"
        region = extra.get("region")
        if not region:
            raise TranscriptionFailure("Azure transcription needs the Speech resource's region or HTTPS endpoint.")
        return f"https://{region}.api.cognitive.microsoft.com"

    def transcription_request_error(self, request: UnifiedTranscriptionRequest, model: str) -> str | None:
        p = request.parameters
        mai = _MAI.get(model)
        if p.prompt is not None and model != _LLM:
            return "This model takes no prompt."
        if p.prompt is not None and len(p.prompt) > MAX_PROMPT_CHARS:
            return "This model takes a prompt of up to 20,000 characters."
        if p.max_speakers is not None and (mai or p.max_speakers < 2):
            return "This model takes a speaker count of 2 to 35." if not mai else "This model takes no speaker count."
        if p.language and not mai and _locale(p.language) is None:
            return "Name the language with its region for this model (en-US, pt-BR)."
        if p.keyterms and mai and len(p.keyterms) > mai[1]:
            return f"This model takes up to {mai[1]:,} key terms."
        formats = _MAI_FORMATS if mai else _FORMATS
        if request.audio_mime and RECORDING_EXTENSIONS.get(request.audio_mime) not in formats:
            return "This model does not take recordings in this format."
        if request.audio_seconds is not None and request.audio_seconds > MAX_SECONDS:
            return "This model takes recordings of up to five hours."
        if request.audio_bytes is not None and request.audio_bytes > MAX_BYTES:
            return "This model takes recordings of up to 500 MB."
        return None

    async def _transcribe(self, request: UnifiedTranscriptionRequest):
        p = request.parameters
        mai = _MAI.get(request.model)
        definition: dict[str, Any] = {"profanityFilterMode": "None"}
        if p.language:
            definition["locales"] = [p.language.split("-", 1)[0].lower() if mai else _locale(p.language)]
        if p.diarization:
            definition["diarization"] = {"enabled": True, **({"maxSpeakers": p.max_speakers} if p.max_speakers else {})}
        if p.keyterms:
            definition["phraseList"] = {"phrases": list(p.keyterms)}
        if mai:
            # Segments split at each change of speaker (and language); words are timed only on request.
            granularity = "word" if p.timestamps == "word" else "segment" if (p.timestamps or p.diarization) else "none"
            definition["enhancedMode"] = {"enabled": True, "model": mai[0], "modelOptions": {"timestamps": granularity}}
        elif request.model == _LLM:
            definition["enhancedMode"] = {"enabled": True, "task": "transcribe",
                                          **({"prompt": [p.prompt]} if p.prompt else {})}
        recording = None
        if request.inline:
            recording = await read_recording(request, max_bytes=MAX_BYTES, limit_label="500 MB",
                                             proxy_url=self.backend.extra.get("outbound_proxy"))
            files: dict[str, Any] = {"audio": (recording.filename, recording.blob, recording.mime)}
        else:
            # Azure fetches the recording itself.
            definition["audioUrl"] = request.audio_uri
            files = {}
        # A form field (no file name), as Azure's own examples send it.
        files["definition"] = (None, json.dumps(definition))
        body = (await self._transcription_call(
            "POST", "/speechtotext/transcriptions:transcribe", params={"api-version": API_VERSION}, files=files,
        )).json()
        segments, words, locales = [], [], []
        for phrase in body.get("phrases") or []:
            if not isinstance(phrase, dict):
                continue
            start, length = phrase.get("offsetMilliseconds"), phrase.get("durationMilliseconds")
            speaker = phrase.get("speaker")
            if phrase.get("locale"):
                locales.append(phrase["locale"])
            segments.append(Piece(text=phrase.get("text") or "", speaker=speaker,
                                  start=start / 1000 if isinstance(start, (int, float)) else None,
                                  end=(start + length) / 1000 if isinstance(start, (int, float))
                                  and isinstance(length, (int, float)) else None))
            for word in phrase.get("words") or []:
                if not isinstance(word, dict):
                    continue
                w_start, w_length = word.get("offsetMilliseconds"), word.get("durationMilliseconds")
                words.append(Piece(text=word.get("text") or "", speaker=speaker,
                                   start=w_start / 1000 if isinstance(w_start, (int, float)) else None,
                                   end=(w_start + w_length) / 1000 if isinstance(w_start, (int, float))
                                   and isinstance(w_length, (int, float)) else None))
        combined = [item.get("text") or "" for item in body.get("combinedPhrases") or [] if isinstance(item, dict)]
        text = "\n".join(t for t in combined if t) if combined else None
        milliseconds = body.get("durationMilliseconds")
        duration = milliseconds / 1000 if isinstance(milliseconds, (int, float)) else \
            self._recording_seconds(request, recording)
        output = transcript(request, text=text, language=locales[0] if locales else None, duration=duration,
                            segments=segments, words=words)
        return output, TranscriptionUsage(input_duration_seconds=duration)
