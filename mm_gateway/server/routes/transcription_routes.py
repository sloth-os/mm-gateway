"""Provider-neutral transcription (speech-to-text): a recording in, its transcript out."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, Path, Request

from mm_gateway.config import KeyConfig
from mm_gateway.schemas.api import TranscriptionRequest, TranscriptionTaskResponse
from mm_gateway.server.auth import get_api_key
from mm_gateway.server.routes._resources import (
    POLL_HEADERS, RESOURCE_HEADERS, IdempotencyKeyHeader, IfNoneMatchHeader, render_resource,
)
from mm_gateway.server.routes._transcription_resources import (
    create_transcription_resource, get_transcription_resource,
)

router = APIRouter(tags=["transcription"])


@router.post("/v1/transcriptions", name="create_transcription", operation_id="createTranscription",
             summary="Create a transcription task", status_code=202, response_model=TranscriptionTaskResponse,
             response_model_exclude_none=True,
             responses={202: {"description": "Transcription accepted.", "headers": RESOURCE_HEADERS}})
async def create_transcription(request: Request, body: Annotated[TranscriptionRequest, Body()],
                               key: Annotated[KeyConfig, Depends(get_api_key)],
                               idempotency_key: IdempotencyKeyHeader = None):
    resource, replayed = await create_transcription_resource(
        request.app.state, body, key, idempotency_key,
        lambda id: str(request.url_for("get_transcription", transcription_id=id)))
    return render_resource(resource, request, resource_url=resource.links.self_url, created=True, replayed=replayed)


@router.get("/v1/transcriptions/{transcription_id}", name="get_transcription", operation_id="getTranscription",
            summary="Retrieve a transcription task", response_model=TranscriptionTaskResponse,
            response_model_exclude_none=True,
            responses={200: {"description": "Current transcription state.", "headers": POLL_HEADERS},
                       304: {"description": "Unchanged transcription."}})
async def get_transcription(request: Request,
                            transcription_id: Annotated[str, Path(description="Opaque transcription id.")],
                            key: Annotated[KeyConfig, Depends(get_api_key)],
                            if_none_match: IfNoneMatchHeader = None):
    url = str(request.url_for("get_transcription", transcription_id=transcription_id))
    resource = await get_transcription_resource(request.app.state, key, transcription_id, url)
    return render_resource(resource, request, resource_url=url)
