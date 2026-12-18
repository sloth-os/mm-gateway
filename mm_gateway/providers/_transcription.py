"""Speech-to-text tasks for adapters: one upstream transcription per task, run by the background monitor.

An adapter implements ``_transcribe(request)``, which returns the finished transcript or, for providers that queue
the work (submit, then poll), a :class:`TranscriptionJob` that ``_poll_transcription`` observes until it is done. A
failed transcription is never submitted again; a transient failure to *read* a queued job is left to the monitor,
which retries it. Shared helpers read the recording (bounded, credential-free downloads), name its container, measure
its length, and build the provider-neutral transcript (timed segments and words, speaker labels, language codes).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx

from mm_gateway.core.base import TranscriptionProvider
from mm_gateway.core.exceptions import ProviderRequestError, ProviderTimeoutError, ValidationError
from mm_gateway.observability.logging import get_logger
from mm_gateway.providers._http import _map_status, make_client
from mm_gateway.providers._speech_media import fetch_media
from mm_gateway.recordings import RECORDING_EXTENSIONS, recording_seconds, recording_type, sniff_recording
from mm_gateway.schemas.api import TranscriptionOutput, TranscriptSegment, TranscriptWord
from mm_gateway.schemas.transcription import (
    TranscriptionUsage, UnifiedTranscriptionRequest, UnifiedTranscriptionTask,
)

log = get_logger("provider.transcription")

# The largest recording the gateway downloads to send on to a provider that takes no URL.
MAX_RECORDING_BYTES = 300 * 1024 * 1024


class TranscriptionFailure(Exception):
    """A failure whose message is safe to show the client (the gateway wrote it, not the provider)."""


@dataclass
class Recording:
    """A recording read for a provider that takes the bytes."""

    blob: bytes
    mime: str
    seconds: float | None = None

    @property
    def extension(self) -> str:
        return RECORDING_EXTENSIONS.get(self.mime, "bin")

    @property
    def filename(self) -> str:
        return f"recording.{self.extension}"


@dataclass
class TranscriptionJob:
    """Work a provider accepted and still runs; ``_poll_transcription`` observes it until it is done."""

    job_id: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class Piece:
    """A timed piece of a provider's transcript: a segment, or a word. ``speaker`` is the provider's own label."""

    text: str
    start: float | None = None
    end: float | None = None
    speaker: Any = None
    confidence: float | None = None


async def read_recording(request: UnifiedTranscriptionRequest, *, max_bytes: int, proxy_url: str | None,
                         limit_label: str | None = None) -> Recording:
    """The recording's bytes (downloaded when it is a URL), within the provider's ``max_bytes``."""
    try:
        blob, declared = await fetch_media(request.audio_uri, max_bytes=min(max_bytes, MAX_RECORDING_BYTES),
                                           proxy_url=proxy_url, label="Recording")
    except ValidationError as exc:
        if "exceeds" in exc.message and limit_label:
            raise TranscriptionFailure(f"The recording exceeds this model's {limit_label} limit.") from exc
        raise TranscriptionFailure(exc.message) from exc
    except Exception as exc:  # noqa: BLE001 - a URL the gateway could not read
        raise TranscriptionFailure("The recording could not be downloaded.") from exc
    if not blob:
        raise TranscriptionFailure("The recording is empty.")
    mime = recording_type(blob, declared)
    return Recording(blob=blob, mime=mime, seconds=recording_seconds(blob, mime))


# --------------------------------------------------------------------------- #
# Transcripts
# --------------------------------------------------------------------------- #

# ISO 639-1, ISO 639-3 and English name of the languages speech-to-text providers name (Whisper's list and others),
# so every transcript reports its language the same way: the ISO 639-1 code when there is one.
_LANGUAGES = """
af afr afrikaans|am amh amharic|ar ara arabic|as asm assamese|az aze azerbaijani|ba bak bashkir|be bel belarusian
bg bul bulgarian|bn ben bengali|bo bod tibetan|br bre breton|bs bos bosnian|ca cat catalan|cs ces czech|cy cym welsh
da dan danish|de deu german|el ell greek|en eng english|es spa spanish|et est estonian|eu eus basque|fa fas persian
fi fin finnish|fo fao faroese|fr fra french|ga gle irish|gl glg galician|gu guj gujarati|ha hau hausa|he heb hebrew
hi hin hindi|hr hrv croatian|ht hat haitian creole|hu hun hungarian|hy hye armenian|id ind indonesian
is isl icelandic|it ita italian|ja jpn japanese|jv jav javanese|ka kat georgian|kk kaz kazakh|km khm khmer
kn kan kannada|ko kor korean|la lat latin|lb ltz luxembourgish|ln lin lingala|lo lao lao|lt lit lithuanian
lv lav latvian|mg mlg malagasy|mi mri maori|mk mkd macedonian|ml mal malayalam|mn mon mongolian|mr mar marathi
ms msa malay|mt mlt maltese|my mya myanmar|ne nep nepali|nl nld dutch|nn nno nynorsk|no nor norwegian
oc oci occitan|pa pan punjabi|pl pol polish|ps pus pashto|pt por portuguese|ro ron romanian|ru rus russian
sa san sanskrit|sd snd sindhi|si sin sinhala|sk slk slovak|sl slv slovenian|sn sna shona|so som somali
sq sqi albanian|sr srp serbian|su sun sundanese|sv swe swedish|sw swa swahili|ta tam tamil|te tel telugu
tg tgk tajik|th tha thai|tk tuk turkmen|tl tgl tagalog|tr tur turkish|tt tat tatar|uk ukr ukrainian|ur urd urdu
uz uzb uzbek|vi vie vietnamese|yi yid yiddish|yo yor yoruba|zh zho chinese|zu zul zulu|ny nya chichewa
ig ibo igbo|ky kir kyrgyz|ku kur kurdish|ckb ckb sorani|fil fil filipino|ast ast asturian|ceb ceb cebuano
lg lug ganda|ga gle irish|om orm oromo|or ori odia|rw kin kinyarwanda|xh xho xhosa|ff ful fulah|kea kea kabuverdianu
yue yue cantonese|haw haw hawaiian|wo wol wolof|nso nso northern sotho|umb umb umbundu|luo luo luo|kam kam kamba
"""
_TO_ISO1: dict[str, str] = {}
for _entry in re.split(r"[|\n]", _LANGUAGES):
    if _entry.strip():
        _code, _three, _name = _entry.split(maxsplit=2)
        for _alias in (_code, _three, _name):
            _TO_ISO1.setdefault(_alias, _code)
# Variants providers use for the same languages.
_TO_ISO1.update({"cmn": "zh", "mandarin": "zh", "chi": "zh", "ger": "de", "fre": "fr", "dut": "nl", "gre": "el",
                 "per": "fa", "cze": "cs", "rum": "ro", "slo": "sk", "alb": "sq", "arm": "hy", "baq": "eu",
                 "bur": "my", "geo": "ka", "ice": "is", "mac": "mk", "mao": "mi", "may": "ms", "wel": "cy",
                 "tib": "bo", "castilian": "es", "flemish": "nl", "moldavian": "ro", "moldovan": "ro",
                 "valencian": "ca", "letzeburgesch": "lb", "pushto": "ps", "panjabi": "pa", "sinhalese": "si",
                 "burmese": "my", "nob": "no", "nb": "no", "hawaiian": "haw", "jw": "jv", "iw": "he", "in": "id"})


def iso_language(value: Any) -> str | None:
    """A provider's language (a code, a locale or an English name) as an ISO 639-1 code, keeping a region."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip().replace("_", "-")
    base, _, region = raw.partition("-")
    code = _TO_ISO1.get(base.lower(), base.lower())
    return f"{code}-{region}" if region else code


def _no_space(char: str) -> bool:
    """Scripts written without spaces between words (Han, kana, Thai, Lao, Khmer, Myanmar) and their punctuation."""
    point = ord(char)
    return (0x3000 <= point <= 0x30FF or 0x3400 <= point <= 0x4DBF or 0x4E00 <= point <= 0x9FFF
            or 0xF900 <= point <= 0xFAFF or 0xFF00 <= point <= 0xFFEF or 0x0E00 <= point <= 0x0EFF
            or 0x1000 <= point <= 0x109F or 0x1780 <= point <= 0x17FF)


def join_words(words: Iterable[str]) -> str:
    """Words as text: a space between them, except around scripts that use none and before closing punctuation."""
    out = ""
    for word in words:
        if not word:
            continue
        if out and not out[-1].isspace() and not word[0].isspace() and not (
                _no_space(out[-1]) or _no_space(word[0]) or word[0] in ",.;:!?%)]}'\"…、。，．！？：；"):
            out += " "
        out += word
    return out.strip()


_SENTENCE_END = (".", "!", "?", "…", "。", "！", "？", "．")


def segments_from_words(words: list[Piece]) -> list[Piece]:
    """Group timed words into segments: a new one at a change of speaker, or after a sentence ends."""
    segments: list[Piece] = []
    current: list[Piece] = []

    def close() -> None:
        if current:
            segments.append(Piece(text=join_words(w.text for w in current), start=current[0].start,
                                  end=current[-1].end, speaker=current[0].speaker))
            current.clear()

    for word in words:
        if current and word.speaker != current[-1].speaker:
            close()
        current.append(word)
        if word.text.rstrip().endswith(_SENTENCE_END):
            close()
    close()
    return segments


def _seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(float(value), 3)


def transcript(request: UnifiedTranscriptionRequest, *, text: str | None = None, language: Any = None,
               duration: float | None = None, segments: list[Piece] | None = None,
               words: list[Piece] | None = None) -> TranscriptionOutput:
    """The provider-neutral transcript of what a provider returned, shaped by what the request asked for.

    Segments come back with ``timestamps`` or ``diarization`` (grouped from words when the provider gives only
    words), words with ``timestamps: word``. Speakers are labelled ``speaker_0``, ``speaker_1``, ... in the order
    they first speak, and only when diarization was asked for. ``text`` defaults to the segments' (or words') text.
    """
    p = request.parameters
    speakers: dict[str, str] = {}

    def label(raw: Any) -> str | None:
        if not p.diarization or raw is None or raw == "":
            return None
        return speakers.setdefault(str(raw), f"speaker_{len(speakers)}")

    words = [word for word in words or [] if word.text and word.text.strip()]
    if not segments and words and (p.timestamps or p.diarization):
        segments = segments_from_words(words)
    segments = [segment for segment in segments or [] if segment.text and segment.text.strip()]
    if text is None:
        text = "\n".join(segment.text.strip() for segment in segments) if segments \
            else join_words(word.text for word in words)
    out_segments = [TranscriptSegment(text=segment.text.strip(), start_seconds=_seconds(segment.start),
                                      end_seconds=_seconds(segment.end), speaker=label(segment.speaker))
                    for segment in segments] if (p.timestamps or p.diarization) else None
    out_words = [TranscriptWord(text=word.text.strip(), start_seconds=_seconds(word.start),
                                end_seconds=_seconds(word.end), speaker=label(word.speaker),
                                confidence=word.confidence if isinstance(word.confidence, (int, float)) else None)
                 for word in words] if p.timestamps == "word" else None
    return TranscriptionOutput(text=(text or "").strip(), language=iso_language(language) or p.language,
                               duration_seconds=_seconds(duration), segments=out_segments, words=out_words)


# --------------------------------------------------------------------------- #
# Transcription by instruction (a multimodal model asked to transcribe)
# --------------------------------------------------------------------------- #

PROMPTED_SHAPE = ('{"language": "<ISO 639-1 code>", "segments": [{"start_seconds": 0.0, "end_seconds": 1.5, '
                  '"speaker": "speaker_1", "text": "..."}]}')


def prompted_instructions(request: UnifiedTranscriptionRequest, *, shape: bool = False) -> str:
    """Instructions that make a general multimodal model transcribe, in the JSON ``shape`` when it has no schema."""
    p = request.parameters
    lines = [
        "Transcribe all speech in this recording verbatim, in the language it is spoken (do not translate or "
        "summarize). Return JSON: the main language as an ISO 639-1 code, and the transcript as segments of one "
        "sentence each, in order. If nothing is said, return no segments.",
    ]
    if shape:
        lines.append(f"Answer with this JSON and nothing else: {PROMPTED_SHAPE}")
    if p.timestamps:
        lines.append("Give each segment's start_seconds and end_seconds: seconds from the start of the recording.")
    if p.diarization:
        lines.append("Label each segment's speaker as speaker_1, speaker_2, ... the same label for the same voice"
                     + (f"; there are at most {p.max_speakers} speakers." if p.max_speakers else "."))
    if p.language:
        lines.append(f"The speech is in the language with the code {p.language}.")
    if p.prompt:
        lines.append(f"Context for the transcript: {p.prompt}")
    if p.keyterms:
        lines.append("Spell these terms exactly as written when they are said: " + "; ".join(p.keyterms))
    return "\n".join(lines)


def prompted_transcript(raw: str | None) -> tuple[list[Piece], str | None]:
    """The segments and language of a model's JSON transcript (fenced or wrapped in prose, it is still found)."""
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1]) if start >= 0 and end > start else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise TranscriptionFailure("The model's transcript was incomplete (the recording may be too long).")
    segments = [Piece(text=str(s.get("text") or ""), start=s.get("start_seconds"), end=s.get("end_seconds"),
                      speaker=s.get("speaker"))
                for s in data.get("segments") or [] if isinstance(s, dict)]
    language = data.get("language") if isinstance(data.get("language"), str) else None
    return segments, language


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #

class TranscriptionTaskMixin(TranscriptionProvider):
    """Each adapter/account owns its tasks. A failed transcription is never submitted again."""

    # How long a queued upstream job may run before the task fails.
    transcription_job_timeout = 6 * 3600.0
    # The provider's own endpoint; ``extra.transcription_base_url`` and then the backend's ``base_url`` override it.
    transcription_base = ""
    # A synchronous transcription of a long recording takes minutes.
    transcription_timeout = 900.0

    def _transcription_base(self) -> str:
        extra = self.backend.extra
        return extra.get("transcription_base_url") or self.backend.base_url or self.transcription_base

    def _transcription_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.backend.api_key}"}

    async def _transcription_call(self, method: str, path: str, *, base: str | None = None,
                                  headers: dict[str, str] | None = None, timeout: float | None = None,
                                  **kwargs: Any) -> httpx.Response:
        """One upstream call through the gateway's client (outbound proxy, request log). An HTTP error status
        raises :class:`ProviderRequestError` carrying the upstream status and the start of its body."""
        try:
            async with make_client(base or self._transcription_base(), timeout=timeout or self.transcription_timeout,
                                   headers={**self._transcription_headers(), **(headers or {})},
                                   proxy_url=self.backend.extra.get("outbound_proxy")) as client:
                request = client.build_request(method, path, **kwargs)
                # A multipart body streams even from bytes: materialize it before the logging hook reads it.
                await request.aread()
                response = await client.send(request)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"Transcription upstream timed out: {exc}", provider=self.name) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Transcription transport failed: {exc}", provider=self.name) from exc
        if response.status_code >= 400:
            raise ProviderRequestError(
                f"Transcription upstream returned {response.status_code}", provider=self.name,
                status_code=_map_status(response.status_code),
                details={"upstream_status": response.status_code, "upstream_body": response.text[:1000]},
            )
        return response

    def _transcription_tasks(self) -> dict[str, dict[str, Any]]:
        if "_transcriptions" not in self.__dict__:
            self._transcriptions: dict[str, dict[str, Any]] = {}
        return self._transcriptions

    async def create_transcription_task(self, request: UnifiedTranscriptionRequest) -> UnifiedTranscriptionTask:
        if reason := self.transcription_request_error(request, request.model):
            raise ValidationError(reason)
        task = UnifiedTranscriptionTask(task_id=f"transcription-{uuid.uuid4().hex}", provider=self.name,
                                        model=request.model, status="pending", created_at=int(time.time()))
        self._transcription_tasks()[task.task_id] = {"request": request.model_copy(deep=True), "task": task,
                                                     "lock": asyncio.Lock()}
        return task.model_copy(deep=True)

    async def get_transcription_task(self, task_id: str) -> UnifiedTranscriptionTask:
        record = self._transcription_tasks().get(task_id)
        if record is None:
            raise ProviderRequestError("Transcription task not found", provider=self.name, status_code=404)
        async with record["lock"]:
            task = record["task"]
            if task.status in {"succeeded", "failed"}:
                return task.model_copy(deep=True)
            request = record["request"]
            job = record.get("job")
            if job is not None:
                # Reading a queued job may fail transiently: the monitor retries; only the job's own end is final.
                try:
                    if time.monotonic() > record["deadline"]:
                        raise TranscriptionFailure("The transcription did not finish in time.")
                    result = await self._poll_transcription(request, job)
                    if result is not None:
                        self._finish_transcription(task, result)
                except (TranscriptionFailure, ValueError, KeyError, TypeError) as exc:
                    self._fail_transcription(task_id, task, exc)
                if task.status in {"succeeded", "failed"}:
                    record.pop("request", None)
                return task.model_copy(deep=True)
            task.status = "running"
            try:
                result = await self._transcribe(request)
                if isinstance(result, TranscriptionJob):
                    record["job"], record["deadline"] = result, time.monotonic() + self.transcription_job_timeout
                else:
                    self._finish_transcription(task, result)
            except Exception as exc:  # noqa: BLE001 - one execution; its failure is cached
                self._fail_transcription(task_id, task, exc)
            if task.status in {"succeeded", "failed"}:
                record.pop("request", None)
            return task.model_copy(deep=True)

    def _finish_transcription(self, task: UnifiedTranscriptionTask,
                              result: tuple[TranscriptionOutput, TranscriptionUsage | None]) -> None:
        output, usage = result
        task.outputs = [output]
        task.usage = usage or TranscriptionUsage()
        if task.usage.input_duration_seconds is None and output.duration_seconds is not None:
            task.usage.input_duration_seconds = output.duration_seconds
        task.status = "succeeded"
        task.completed_at = int(time.time())

    def _fail_transcription(self, task_id: str, task: UnifiedTranscriptionTask, exc: BaseException) -> None:
        log.warning("transcription_task_failed", provider=self.name, task_id=task_id, error=str(exc))
        task.status = "failed"
        task.error = str(exc) if isinstance(exc, TranscriptionFailure) else "Transcription failed."
        task.completed_at = int(time.time())

    async def _transcribe(self, request: UnifiedTranscriptionRequest
                          ) -> tuple[TranscriptionOutput, TranscriptionUsage | None] | TranscriptionJob:
        raise NotImplementedError

    async def _poll_transcription(self, request: UnifiedTranscriptionRequest, job: TranscriptionJob
                                  ) -> tuple[TranscriptionOutput, TranscriptionUsage | None] | None:
        """The finished transcript of a queued job, ``None`` while it runs."""
        raise NotImplementedError

    def _recording_seconds(self, request: UnifiedTranscriptionRequest, recording: Recording | None = None
                           ) -> float | None:
        """What the gateway knows of the recording's length, for usage the provider does not report."""
        return (recording.seconds if recording is not None else None) or request.audio_seconds


__all__ = [
    "MAX_RECORDING_BYTES",
    "PROMPTED_SHAPE",
    "Piece",
    "Recording",
    "TranscriptionFailure",
    "TranscriptionJob",
    "TranscriptionTaskMixin",
    "iso_language",
    "join_words",
    "prompted_instructions",
    "prompted_transcript",
    "read_recording",
    "recording_seconds",
    "recording_type",
    "segments_from_words",
    "sniff_recording",
    "transcript",
]
