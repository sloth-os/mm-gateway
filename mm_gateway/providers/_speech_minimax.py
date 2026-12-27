"""MiniMax T2A v2 (with word timings), file-upload/voice-clone and voice-design translation."""

from __future__ import annotations

import json
import uuid
from urllib.parse import urlsplit

from mm_gateway.providers._speech import (
    MIME_TYPES, CreatedVoice, SpeechDesignMixin, SpeechTaskMixin, inline_audio, preview_audio, spoken_words,
)
from mm_gateway.providers._speech_media import fetch_media, load_voice_sample
from mm_gateway.schemas.api import AudioOutput
from mm_gateway.schemas.audio import AudioUsage, UnifiedAudioRequest, UnifiedVoiceDesignRequest, UnifiedVoiceRequest

_LANGUAGES = dict(zip(
    "zh en ar ru es fr pt de tr nl uk vi id ja it ko th pl ro el cs fi hi bg da he ms fa sk sv hr tl hu no sl ca nn ta af".split(),
    "Chinese English Arabic Russian Spanish French Portuguese German Turkish Dutch Ukrainian Vietnamese Indonesian Japanese Italian Korean Thai Polish Romanian Greek Czech Finnish Hindi Bulgarian Danish Hebrew Malay Persian Slovak Swedish Croatian Filipino Hungarian Norwegian Slovenian Catalan Nynorsk Tamil Afrikaans".split(),
    strict=True,
))
# Uploads for cloning (purpose voice_clone, 10 s-5 min) and for the prompt clip (purpose prompt_audio, under 8 s).
_SAMPLE_TYPES = {"audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/mp4", "audio/x-m4a"}
_MAX_SAMPLE_BYTES = 20_000_000
# text_validation: the expected transcript of the cloning sample, checked by ASR.
_MAX_VALIDATION_CHARS = 200
_MAX_DESIGN_PREVIEW_CHARS = 500
# A subtitle file takes about 160 bytes a character of text (measured 2026-12-22); a request has at most 9,999.
_MAX_SUBTITLE_BYTES = 8 * 1024 * 1024
# A prompt clip's transcript must end with punctuation (prompt_text).
_PUNCTUATION = tuple(".!?;:,…。！？；：，、\"'”’)")


def _result(response):
    data = response.json()
    if (data.get("base_resp") or {}).get("status_code", 0) != 0:
        raise ValueError("MiniMax rejected the speech request")
    return data


def _language_boost(language: str) -> str:
    return "Chinese,Yue" if language == "zh-yue" else _LANGUAGES[language]


def _language_error(language: str | None, model: str) -> str | None:
    if language and language not in _LANGUAGES and language != "zh-yue":
        return "This model does not support the requested language code."
    if language in {"fa", "tl", "ta"} and model.startswith(("speech-01", "speech-02")):
        return "This speech model does not support the requested language."
    return None


def _remote_audio(url: str) -> AudioOutput:
    suffix = urlsplit(url).path.rsplit(".", 1)[-1].lower()
    return AudioOutput(uri=url, mime_type=MIME_TYPES.get({"ogg": "opus"}.get(suffix, suffix)))


class MiniMaxSpeechMixin(SpeechDesignMixin, SpeechTaskMixin):
    audio_models = ["speech-2.8-hd", "speech-2.8-turbo", "speech-2.6-hd", "speech-2.6-turbo",
                    "speech-02-hd", "speech-02-turbo", "speech-01-hd", "speech-01-turbo"]
    # An opt-in aggregator ID. The native endpoint takes no model.
    voice_design_models = ["minimax-voice-design"]
    default_voice = "English_expressive_narrator"
    default_speech_base = "https://api.minimax.io"

    def _speech_base(self, *, design: bool = False) -> str:
        # Every MiniMax path starts with /v1; an endpoint configured as ".../v1" (an aggregator's, say) names it too.
        base = super()._speech_base(design=design).rstrip("/")
        return base.removesuffix("/v1") or base

    def audio_request_error(self, request, model):
        if isinstance(request, UnifiedVoiceDesignRequest):
            preview = request.parameters.preview_text
            if not preview or len(preview) > _MAX_DESIGN_PREVIEW_CHARS:
                return "This voice design model requires preview text of up to 500 characters."
            if request.parameters.language is not None:
                return "This voice design model takes the language from the description and preview text."
            return None
        if isinstance(request, UnifiedVoiceRequest):
            p = request.parameters
            if len(request.sample_parts()) != 1:
                return "This cloning model requires one sample."
            if request.consent.recording_uri or p.description is not None:
                return "This cloning model does not accept a separate consent recording or description."
            sample = request.sample_parts()[0]
            if sample.transcript and len(sample.transcript) > _MAX_VALIDATION_CHARS:
                return "This cloning model checks a sample transcript of up to 200 characters."
            prompt = request.prompt_part()
            if prompt and not prompt.transcript.rstrip().endswith(_PUNCTUATION):
                return "This cloning model needs a prompt-clip transcript that ends with punctuation."
            return _language_error(p.language, model)
        p = request.parameters
        if not request.native_voice_id and p.voice not in self.voice_presets():
            return "Voice preset is unavailable for this model."
        if p.instructions is not None or p.seed is not None:
            return "This model does not support separate instructions or a seed."
        if p.file_format == "aac":
            return "This model does not support AAC output."
        if p.sample_rate_hz is not None and p.sample_rate_hz not in {8000, 16000, 22050, 24000, 32000, 44100}:
            return "This model does not support the requested sample rate."
        if p.speed is not None and not 0.5 <= p.speed <= 2:
            return "This model supports speed from 0.5 to 2."
        if p.bitrate_kbps is not None and (p.bitrate_kbps not in {32, 64, 128, 256}
                                         or p.file_format not in {None, "mp3"}):
            return "This model only supports 32, 64, 128 or 256 kbps MP3 bitrate."
        return _language_error(p.language, model)

    async def _synthesize(self, request: UnifiedAudioRequest):
        p = request.parameters
        fmt = p.file_format or "mp3"
        voice = {"voice_id": self._voice_id(request)}
        if p.speed is not None:
            voice["speed"] = p.speed
        audio = {"format": fmt}
        if p.sample_rate_hz is not None:
            audio["sample_rate"] = p.sample_rate_hz
        if p.bitrate_kbps is not None:
            audio["bitrate"] = p.bitrate_kbps * 1000
        body = {"model": request.model, "text": request.text, "stream": False,
                "voice_setting": voice, "audio_setting": audio,
                "output_format": "url" if p.delivery == "remote" else "hex"}
        if p.language:
            body["language_boost"] = _language_boost(p.language)
        if p.timestamps == "word":
            body.update(subtitle_enable=True, subtitle_type="word")
        result = _result(await self._speech_request("v1/t2a_v2", json=body))
        data = result.get("data") or {}
        if data.get("status") != 2 or not data.get("audio"):
            # The non-streaming endpoint has no job handle to poll. Never issue
            # the synthesis again in response to an incomplete result.
            raise ValueError("MiniMax returned incomplete audio")
        extra = result.get("extra_info") or {}
        duration = extra["audio_length"] / 1000 if extra.get("audio_length") is not None else None
        details = {"duration_seconds": duration, "sample_rate_hz": extra.get("audio_sample_rate"),
                   "channels": extra.get("audio_channel"),
                   "words": await self._word_timings(data.get("subtitle_file")) if p.timestamps == "word" else None}
        if p.delivery == "remote":
            if not data["audio"].startswith(("http://", "https://")):
                raise ValueError("MiniMax returned no remote audio URL")
            output = AudioOutput(uri=data["audio"], mime_type=MIME_TYPES[fmt], **details)
        else:
            output = inline_audio(bytes.fromhex(data["audio"]), fmt, **details)
        usage = AudioUsage(input_characters=extra.get("usage_characters", len(request.text)), duration_seconds=duration)
        return [output], usage

    async def _read_words(self, source):
        """The subtitle file: segments of timed tokens in milliseconds. A token is a part of a word, a punctuation
        mark or a space ("Ro", "s", "ie", "."), so words are the runs between spaces. A line break has no token: only
        the tokens' offsets in the text (``word_begin``, ``word_end``) show that something stood between them."""
        if not source:
            return []
        blob, _ = await fetch_media(source, max_bytes=_MAX_SUBTITLE_BYTES, label="Word timings",
                                    proxy_url=self.backend.extra.get("outbound_proxy"))
        pieces, after = [], None
        for segment in json.loads(blob):
            for token in segment.get("timestamped_words") or []:
                start, end = token["time_begin"] / 1000, token["time_end"] / 1000
                if after is not None and token.get("word_begin") != after:
                    pieces.append((" ", start, start))
                after = token.get("word_end")
                pieces.append((token["word"], start, end))
        return spoken_words(pieces)

    async def _upload(self, uri: str, purpose: str) -> int:
        sample = await load_voice_sample(uri, proxy_url=self.backend.extra.get("outbound_proxy"))
        if sample[2] not in _SAMPLE_TYPES:
            raise ValueError("MiniMax cloning requires MP3, M4A or WAV")
        if len(sample[1]) > _MAX_SAMPLE_BYTES:
            raise ValueError("MiniMax cloning sample exceeds 20 MB")
        upload = _result(await self._speech_request("v1/files/upload", data={"purpose": purpose},
                                                  files={"file": sample}))
        return int(upload["file"]["file_id"])

    async def _clone(self, request: UnifiedVoiceRequest) -> CreatedVoice:
        p = request.parameters
        sample = request.sample_parts()[0]
        native_id = f"Gateway{uuid.uuid4().hex}"
        body = {"file_id": await self._upload(sample.uri, "voice_clone"), "voice_id": native_id}
        if prompt := request.prompt_part():
            body["clone_prompt"] = {"prompt_audio": await self._upload(prompt.uri, "prompt_audio"),
                                    "prompt_text": prompt.transcript}
        if sample.transcript:
            body["text_validation"] = sample.transcript
        if p.remove_background_noise is not None:
            body["need_noise_reduction"] = p.remove_background_noise
        if p.normalize_volume is not None:
            body["need_volume_normalization"] = p.normalize_volume
        if p.language:
            body["language_boost"] = _language_boost(p.language)
        if p.preview_text:
            # The preview is read with the clone's own model and billed at its speech rate.
            body.update(text=p.preview_text, model=request.model)
        result = _result(await self._speech_request("v1/voice_clone", json=body))
        sensitive = result.get("input_sensitive")
        if sensitive is True or (isinstance(sensitive, dict) and sensitive.get("type", 0) != 0):
            raise ValueError("MiniMax rejected the cloning sample")
        preview, usage = None, None
        if p.preview_text:
            demo = result.get("demo_audio") or ""
            if demo.startswith(("http://", "https://")):
                preview = _remote_audio(demo)
            characters = (result.get("extra_info") or {}).get("usage_characters")
            usage = AudioUsage(input_characters=characters if characters is not None else len(p.preview_text))
        return CreatedVoice(native_id, preview=preview, usage=usage)

    async def _design(self, request: UnifiedVoiceDesignRequest) -> CreatedVoice:
        body = {"prompt": request.description, "preview_text": request.parameters.preview_text}
        # An aggregator routes voice design by a model name of its own; MiniMax's API takes none.
        if design_model := self.backend.extra.get("voice_design_model"):
            body["model"] = design_model
        result = _result(await self._speech_request("v1/voice_design", design=True, json=body))
        native_id = result.get("voice_id")
        trial = result.get("trial_audio")
        preview = preview_audio(bytes.fromhex(trial)) if trial else None
        return CreatedVoice(native_id, preview=preview,
                            usage=AudioUsage(input_characters=len(request.parameters.preview_text)))
