"""Transcription resources shared by REST and MCP."""

from __future__ import annotations

from mm_gateway.core.exceptions import TaskNotFoundError
from mm_gateway.schemas.api import TranscriptionTaskResponse
from mm_gateway.server.auth import authorize_task_access
from mm_gateway.server.routes._resources import (
    find_idempotent_record, new_record, remember_create_response, replay_resource,
    request_fingerprint, served_model,
)
from mm_gateway.translators.rest import from_transcription_request, to_transcription_response


async def create_transcription_resource(state, body, key, idempotency_key, url_for):
    """Accept a transcription (or replay the one an idempotency key already made)."""
    store = state.task_store
    fingerprint = request_fingerprint(body)
    async with store.idempotency_guard(key.id, "transcription", idempotency_key):
        record = await find_idempotent_record(store, owner_key_id=key.id, modality="transcription",
                                             idempotency_key=idempotency_key, fingerprint=fingerprint)
        if record:
            authorize_task_access(state.registry, key, record)
            return replay_resource(record, TranscriptionTaskResponse, resource_url=url_for(record.task_id)), True
        task = await state.transcription_service.create(from_transcription_request(body), key=key,
                                                        routing=body.routing, wait=False)
        record = new_record("trn", task, model=served_model(body.model, task), modality="transcription",
                            metadata=body.metadata, owner_key_id=key.id, idempotency_key=idempotency_key,
                            request_fingerprint=fingerprint if idempotency_key else None)
        resource = to_transcription_response(task, record, self_url=url_for(record.task_id))
        remember_create_response(record, resource)
        await store.put(record)
        return resource, False


async def get_transcription_resource(state, key, id, self_url):
    record = await state.task_store.get(id)
    if record is None or record.modality != "transcription":
        raise TaskNotFoundError("Transcription not found.")
    authorize_task_access(state.registry, key, record)
    task = await state.transcription_service.get(record.provider_task_id or id, backend_name=record.provider)
    return to_transcription_response(task, record, self_url=self_url)
