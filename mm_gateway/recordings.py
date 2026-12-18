"""Recordings to transcribe: their container (from the declared media type or their first bytes) and length.

Neutral helpers shared by the request translator (which measures an inline recording for routing and estimates),
the router and the transcription adapters.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable

# Media types of recordings, by container, and the file extension a provider infers the format from.
RECORDING_EXTENSIONS = {
    "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/mpga": "mp3", "audio/wav": "wav", "audio/x-wav": "wav",
    "audio/wave": "wav", "audio/vnd.wave": "wav", "audio/flac": "flac", "audio/x-flac": "flac", "audio/ogg": "ogg",
    "audio/opus": "opus", "audio/webm": "webm", "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/m4a": "m4a",
    "audio/aac": "aac", "audio/x-aac": "aac", "audio/amr": "amr", "audio/3gpp": "3gp", "audio/x-ms-wma": "wma",
    "audio/aiff": "aiff", "audio/x-aiff": "aiff", "audio/pcm": "pcm", "audio/l16": "pcm",
    "video/mp4": "mp4", "video/mpeg": "mpeg", "video/webm": "webm", "video/quicktime": "mov",
    "video/x-matroska": "mkv", "video/x-msvideo": "avi", "video/3gpp": "3gp", "video/x-flv": "flv",
}
# Media types that name no container: the recording's own bytes decide.
_GENERIC_TYPES = {"", "application/octet-stream", "binary/octet-stream", "application/binary",
                  "application/x-www-form-urlencoded", "text/plain"}


def sniff_recording(blob: bytes) -> str | None:
    """The media type of a recording, from its first bytes (``None`` when none matches)."""
    head = blob[:64]
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio/wav"
    if head[:4] == b"fLaC":
        return "audio/flac"
    if head[:4] == b"OggS":
        return "audio/ogg"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm" if b"webm" in blob[:64] else "video/x-matroska"
    if head[4:8] == b"ftyp":
        # The major brand, then the compatible ones.
        brands = blob[8:max(12, min(int.from_bytes(head[:4], "big"), 64))]
        if b"M4A " in brands or b"M4B " in brands:
            return "audio/mp4"
        if brands.startswith(b"qt"):
            return "video/quicktime"
        if brands.startswith(b"3g"):
            return "video/3gpp"
        return "video/mp4"
    if head[:6] == b"#!AMR\n" or head[:9] == b"#!AMR-WB\n":
        return "audio/amr"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "audio/aiff"
    if head[:3] == b"ID3":
        return "audio/mpeg"
    if len(head) >= 2 and head[0] == 0xFF:
        if head[1] & 0xF6 == 0xF0:
            return "audio/aac"  # ADTS
        if head[1] & 0xE0 == 0xE0:
            return "audio/mpeg"
    return None


def recording_type(blob: bytes, declared: str | None) -> str:
    """The recording's media type: the declared one when it names a container, else what its bytes are."""
    declared = (declared or "").split(";", 1)[0].strip().lower()
    if declared in RECORDING_EXTENSIONS:
        return declared
    return sniff_recording(blob) or declared or "application/octet-stream"


# --------------------------------------------------------------------------- #
# Recording length
# --------------------------------------------------------------------------- #

_MP3_BITRATES = {  # kbps by (MPEG-1?, layer)
    (True, 1): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    (True, 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    (True, 3): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    (False, 1): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
    (False, 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    (False, 3): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
}
_MP3_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}


def _wav_seconds(blob: bytes) -> float | None:
    offset, byte_rate = 12, None
    while offset + 8 <= len(blob):
        chunk, size = blob[offset:offset + 4], struct.unpack_from("<I", blob, offset + 4)[0]
        body = offset + 8
        if chunk == b"fmt " and body + 12 <= len(blob):
            byte_rate = struct.unpack_from("<I", blob, body + 8)[0]
        elif chunk == b"data":
            available = len(blob) - body
            if size in (0, 0xFFFFFFFF) or size > available:
                size = available
            return size / byte_rate if byte_rate else None
        offset = body + size + (size & 1)
    return None


def _flac_seconds(blob: bytes) -> float | None:
    # STREAMINFO is the first metadata block: 20-bit sample rate, 36-bit total samples.
    if len(blob) < 8 + 18 + 4:
        return None
    info = blob[8:8 + 34]
    packed = int.from_bytes(info[10:18], "big")
    rate = packed >> 44
    total = packed & ((1 << 36) - 1)
    return total / rate if rate and total else None


def _mp3_seconds(blob: bytes) -> float | None:
    offset = 0
    if blob[:3] == b"ID3" and len(blob) >= 10:
        size = blob[6] << 21 | blob[7] << 14 | blob[8] << 7 | blob[9]
        offset = 10 + size + (10 if blob[5] & 0x10 else 0)
    # The first frame header after any tag (skip a little padding).
    limit = min(len(blob) - 4, offset + 64 * 1024)
    while offset < limit and not (blob[offset] == 0xFF and blob[offset + 1] & 0xE0 == 0xE0):
        offset += 1
    if offset >= limit:
        return None
    header = int.from_bytes(blob[offset:offset + 4], "big")
    version, layer_bits = (header >> 19) & 3, (header >> 17) & 3
    bitrate_index, rate_index = (header >> 12) & 15, (header >> 10) & 3
    if version == 1 or layer_bits == 0 or bitrate_index in (0, 15) or rate_index == 3:
        return None
    mpeg1, layer = version == 3, 4 - layer_bits
    rate = _MP3_RATES[version][rate_index]
    samples = 384 if layer == 1 else 1152 if (layer == 2 or mpeg1) else 576
    # A Xing/Info (or VBRI) header gives the number of frames of a VBR file.
    mono = (header >> 6) & 3 == 3
    side = (17 if mono else 32) if mpeg1 else (9 if mono else 17)
    xing = offset + 4 + side
    if blob[xing:xing + 4] in (b"Xing", b"Info") and struct.unpack_from(">I", blob, xing + 4)[0] & 1:
        frames = struct.unpack_from(">I", blob, xing + 8)[0]
        return frames * samples / rate if frames else None
    if blob[offset + 36:offset + 40] == b"VBRI":
        frames = struct.unpack_from(">I", blob, offset + 36 + 14)[0]
        return frames * samples / rate if frames else None
    bitrate = _MP3_BITRATES[(mpeg1, layer)][bitrate_index] * 1000
    return (len(blob) - offset) * 8 / bitrate


def _ogg_seconds(blob: bytes) -> float | None:
    # The last page's granule position counts samples: 48 kHz for Opus (less its pre-skip), the stream's rate for
    # Vorbis (from its identification header).
    head = blob[:4096]
    if (index := head.find(b"OpusHead")) >= 0 and index + 12 <= len(head):
        rate, skip = 48000, struct.unpack_from("<H", head, index + 10)[0]
    elif (index := head.find(b"\x01vorbis")) >= 0 and index + 16 <= len(head):
        rate, skip = struct.unpack_from("<I", head, index + 12)[0], 0
    else:
        return None
    last = blob.rfind(b"OggS")
    if last < 0 or last + 14 > len(blob) or not rate:
        return None
    granule = struct.unpack_from("<q", blob, last + 6)[0]
    return max(0, granule - skip) / rate if granule > 0 else None


def _mp4_seconds(blob: bytes) -> float | None:
    # moov > mvhd: a timescale and a duration (32-bit in version 0, 64-bit in version 1).
    def boxes(start: int, end: int) -> Iterable[tuple[bytes, int, int]]:
        offset = start
        while offset + 8 <= end:
            size, kind = struct.unpack_from(">I4s", blob, offset)
            header = 8
            if size == 1 and offset + 16 <= end:
                size, header = struct.unpack_from(">Q", blob, offset + 8)[0], 16
            elif size == 0:
                size = end - offset
            if size < header:
                return
            yield kind, offset + header, min(offset + size, end)
            offset += size

    for kind, body, end in boxes(0, len(blob)):
        if kind != b"moov":
            continue
        for inner, inner_body, _ in boxes(body, end):
            if inner != b"mvhd" or inner_body + 32 > len(blob):
                continue
            if blob[inner_body] == 1:
                scale, duration = struct.unpack_from(">IQ", blob, inner_body + 20)
            else:
                scale, duration = struct.unpack_from(">II", blob, inner_body + 12)
            return duration / scale if scale and duration not in (0, 0xFFFFFFFF) else None
    return None


def recording_seconds(blob: bytes, mime: str | None = None) -> float | None:
    """The length of a WAV, FLAC, MP3, Ogg (Opus, Vorbis) or MP4/M4A/MOV recording; ``None`` for other containers
    or when its headers do not say."""
    mime = recording_type(blob, mime)
    try:
        if mime in ("audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"):
            seconds = _wav_seconds(blob)
        elif mime in ("audio/flac", "audio/x-flac"):
            seconds = _flac_seconds(blob)
        elif mime in ("audio/mpeg", "audio/mp3", "audio/mpga"):
            seconds = _mp3_seconds(blob)
        elif mime in ("audio/ogg", "audio/opus"):
            seconds = _ogg_seconds(blob)
        elif mime in ("audio/mp4", "audio/x-m4a", "audio/m4a", "video/mp4", "video/quicktime", "video/3gpp"):
            seconds = _mp4_seconds(blob)
        else:
            seconds = None
    except (struct.error, IndexError, KeyError, ValueError):
        seconds = None
    return round(seconds, 3) if seconds and seconds > 0 else None


__all__ = ["RECORDING_EXTENSIONS", "recording_seconds", "recording_type", "sniff_recording"]
