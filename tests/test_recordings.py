"""Recording containers and lengths, and the provider-neutral transcript the adapters build."""

from __future__ import annotations

import io
import struct
import wave

import pytest

from mm_gateway.providers._transcription import (
    Piece, TranscriptionFailure, iso_language, join_words, prompted_transcript, segments_from_words, transcript,
)
from mm_gateway.recordings import recording_seconds, recording_type, sniff_recording
from mm_gateway.schemas.api import TranscriptionParameters
from mm_gateway.schemas.transcription import UnifiedTranscriptionRequest


def wav(seconds: float, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(rate * seconds))
    return buffer.getvalue()


def flac(seconds: float, rate: int = 16000) -> bytes:
    packed = (rate << 44) | (0 << 41) | (15 << 36) | int(rate * seconds)
    streaminfo = b"\x10\x00\x10\x00" + b"\x00" * 6 + packed.to_bytes(8, "big") + b"\x00" * 16
    return b"fLaC" + b"\x80\x00\x00\x22" + streaminfo + b"\x00" * 64


def mp3_cbr(frames: int) -> bytes:
    # MPEG-1 Layer III, 128 kbps, 44.1 kHz, no padding: 417-byte frames.
    frame = b"\xff\xfb\x90\x00" + b"\x00" * 413
    return b"ID3\x04\x00\x00\x00\x00\x00\x0a" + b"\x00" * 10 + frame * frames


def mp3_vbr(frames: int) -> bytes:
    header = b"\xff\xfb\x90\x00" + b"\x00" * 32 + b"Xing" + struct.pack(">II", 1, frames)
    return header + b"\x00" * 2000


def opus(seconds: float, pre_skip: int = 312) -> bytes:
    head = b"OggS\x00\x02" + (0).to_bytes(8, "little") + b"\x00" * 13 + b"OpusHead\x01\x01" + pre_skip.to_bytes(2, "little")
    last = b"OggS\x00\x04" + int(48000 * seconds + pre_skip).to_bytes(8, "little", signed=True) + b"\x00" * 30
    return head + b"\x00" * 100 + last


def m4a(seconds: float, scale: int = 44100) -> bytes:
    ftyp = struct.pack(">I4s4sI4s", 20, b"ftyp", b"M4A ", 0, b"M4A ")
    mvhd_body = b"\x00\x00\x00\x00" + struct.pack(">IIII", 0, 0, scale, int(seconds * scale)) + b"\x00" * 80
    mvhd = struct.pack(">I4s", 8 + len(mvhd_body), b"mvhd") + mvhd_body
    moov = struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    return ftyp + moov


@pytest.mark.parametrize("blob, mime, seconds", [
    (wav(3), "audio/wav", 3.0),
    (flac(2.5), "audio/flac", 2.5),
    (mp3_vbr(1000), "audio/mpeg", 26.122),
    (opus(2.0), "audio/ogg", 2.0),
    (m4a(12.5), "audio/mp4", 12.5),
])
def test_recording_lengths_from_container_headers(blob, mime, seconds):
    assert recording_type(blob, None) == mime
    assert recording_seconds(blob) == pytest.approx(seconds, abs=0.01)


def test_cbr_mp3_length_from_its_bitrate_and_unknown_containers_have_none():
    assert recording_seconds(mp3_cbr(100), "audio/mpeg") == pytest.approx(100 * 417 * 8 / 128000, abs=0.01)
    assert recording_seconds(b"\x1a\x45\xdf\xa3webm" + b"\x00" * 64) is None
    assert recording_seconds(b"not audio at all", "audio/wav") is None


def test_declared_types_win_unless_generic():
    blob = wav(1)
    assert recording_type(blob, "audio/x-wav") == "audio/x-wav"
    assert recording_type(blob, "application/octet-stream") == "audio/wav"
    assert recording_type(blob, "audio/mpeg; charset=binary") == "audio/mpeg"
    assert sniff_recording(b"#!AMR\n....") == "audio/amr"
    assert sniff_recording(b"\x00\x00\x00\x18ftypqt  " + b"\x00" * 16) == "video/quicktime"


@pytest.mark.parametrize("value, code", [
    ("english", "en"), ("eng", "en"), ("en", "en"), ("en-US", "en-US"), ("zh_CN", "zh-CN"), ("cmn", "zh"),
    ("Chinese", "zh"), ("yue", "yue"), ("", None), (None, None), ("xx", "xx"),
])
def test_languages_become_iso_639_1(value, code):
    assert iso_language(value) == code


def test_words_join_with_spaces_except_where_scripts_use_none():
    assert join_words(["Hello", ",", "world", "."]) == "Hello, world."
    assert join_words(["你", "好", "。", "OK"]) == "你好。OK"
    assert join_words([" send", " the", "report"]) == "send the report"


def request(**parameters) -> UnifiedTranscriptionRequest:
    return UnifiedTranscriptionRequest(model="m", audio_uri="https://example.test/a.mp3",
                                       parameters=TranscriptionParameters(**parameters))


def test_segments_group_words_by_speaker_and_sentence():
    words = [Piece("Hi", 0, 0.2, "A"), Piece("there.", 0.2, 0.5, "A"), Piece("How", 0.6, 0.8, "A"),
             Piece("are", 0.8, 1.0, "A"), Piece("you?", 1.0, 1.2, "B")]
    segments = segments_from_words(words)
    assert [(s.text, s.start, s.end, s.speaker) for s in segments] == [
        ("Hi there.", 0, 0.5, "A"), ("How are", 0.6, 1.0, "A"), ("you?", 1.0, 1.2, "B")]


def test_transcript_keeps_what_was_asked_for_and_labels_speakers_in_order():
    words = [Piece("Yes.", 0.0, 0.4, 7), Piece("No.", 0.5, 0.9, 3), Piece("Maybe.", 1.0, 1.5, 7)]
    plain = transcript(request(), language="english", duration=1.5, words=words)
    assert plain.text == "Yes. No. Maybe." and plain.language == "en"
    assert plain.segments is None and plain.words is None and plain.duration_seconds == 1.5
    timed = transcript(request(timestamps="segment"), words=words)
    assert [s.speaker for s in timed.segments] == [None, None, None] and timed.words is None
    labelled = transcript(request(timestamps="word", diarization=True), words=words)
    assert [s.speaker for s in labelled.segments] == ["speaker_0", "speaker_1", "speaker_0"]
    assert [w.speaker for w in labelled.words] == ["speaker_0", "speaker_1", "speaker_0"]
    # A language the provider does not report is the one the request named.
    assert transcript(request(language="fr"), text="Bonjour").language == "fr"


def test_prompted_transcripts_are_found_in_fences_and_prose():
    segments, language = prompted_transcript(
        'Here it is:\n```json\n{"language": "en", "segments": [{"start_seconds": 0, "end_seconds": 1.2, '
        '"speaker": "speaker_1", "text": "Hello."}]}\n```')
    assert language == "en" and [(s.text, s.end, s.speaker) for s in segments] == [("Hello.", 1.2, "speaker_1")]
    with pytest.raises(TranscriptionFailure):
        prompted_transcript('{"language": "en", "segments": [{"text": "cut off')
