"""Bounded, credential-free downloads of client media: voice samples and recordings to transcribe."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import socket

import httpx

from mm_gateway.core.exceptions import ValidationError
from mm_gateway.providers._http import proxy_kwargs

MAX_SAMPLE_BYTES = 20 * 1024 * 1024
_EXTENSIONS = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/mpeg": "mp3",
               "audio/mp3": "mp3", "audio/mp4": "m4a", "audio/x-m4a": "m4a",
               "audio/ogg": "ogg", "audio/aac": "aac", "audio/flac": "flac", "audio/webm": "webm"}


async def _public_url(url: httpx.URL, label: str = "Voice sample") -> httpx.URL:
    if url.scheme not in {"http", "https"} or not url.host or url.username or url.password:
        raise ValidationError(f"{label} URLs must use HTTP(S).")
    try:
        addresses = await asyncio.get_running_loop().getaddrinfo(
            url.host, url.port or (443 if url.scheme == "https" else 80), type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        raise ValidationError(f"{label} host could not be resolved.") from exc
    ips = [entry[4][0] for entry in addresses]
    if not ips or any(not ipaddress.ip_address(ip).is_global or ipaddress.ip_address(ip).is_multicast for ip in ips):
        raise ValidationError(f"{label} URLs must resolve to public addresses.")
    # Pin the validated IP for the connection, avoiding a second DNS lookup.
    return url.copy_with(host=ips[0])


async def fetch_media(uri: str, *, max_bytes: int, proxy_url: str | None = None,
                      label: str = "Media") -> tuple[bytes, str]:
    """``(bytes, media type)`` of a base64 data URI or a public HTTP(S) URL, at most ``max_bytes``.

    Downloads follow at most three redirects, resolve only public addresses and pin the validated one for the
    connection (TLS verification and SNI keep the original host), and send no provider credentials. The media type
    is the data URI's or the response's ``Content-Type`` (lower case, without parameters).
    """
    if uri.lower().startswith("data:"):
        header, _, data = uri.partition(",")
        mime = header[5:].split(";", 1)[0].lower()
        blob = base64.b64decode(data, validate=True)
        if len(blob) > max_bytes:
            raise ValidationError(f"{label} exceeds {max_bytes // (1024 * 1024)} MiB.")
        return blob, mime
    url = httpx.URL(uri)
    async with httpx.AsyncClient(timeout=60, **proxy_kwargs(proxy_url)) as client:
        for redirect in range(4):
            pinned = await _public_url(url, label)
            # Keep TLS SNI/certificate verification and HTTP Host on the
            # original hostname. No provider headers are sent to media hosts.
            async with client.stream("GET", pinned, headers={"Host": url.netloc.decode()},
                                     extensions={"sni_hostname": url.host}) as response:
                if response.is_redirect:
                    if redirect == 3 or "location" not in response.headers:
                        raise ValidationError(f"{label} redirect limit exceeded.")
                    url = url.join(response.headers["location"])
                    continue
                response.raise_for_status()
                mime = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                blob = bytearray()
                async for chunk in response.aiter_bytes():
                    blob.extend(chunk)
                    if len(blob) > max_bytes:
                        raise ValidationError(f"{label} exceeds {max_bytes // (1024 * 1024)} MiB.")
                return bytes(blob), mime
    raise ValidationError(f"{label} redirect limit exceeded.")  # pragma: no cover - the loop returns or raises


async def load_voice_sample(uri: str, *, proxy_url: str | None = None) -> tuple[str, bytes, str]:
    blob, mime = await fetch_media(uri, max_bytes=MAX_SAMPLE_BYTES, proxy_url=proxy_url, label="Voice sample")
    if mime not in _EXTENSIONS or not blob or len(blob) > MAX_SAMPLE_BYTES:
        raise ValidationError("Voice sample must contain supported audio of up to 20 MiB.")
    return f"sample.{_EXTENSIONS[mime]}", blob, mime
