"""Ready voices are kept on disk: reuse, ownership and replays across two processes on one state file."""

from __future__ import annotations

import asyncio
import json
import stat
import sys
import types

import httpx
import pytest

from mm_gateway.config import BackendConfig, KeyConfig, Settings
from mm_gateway.core.exceptions import ConfigError
from mm_gateway.observability.metrics import STORE as METRICS, render_prometheus
from mm_gateway.providers._speech import CreatedVoice, SpeechDesignMixin, SpeechTaskMixin, inline_audio, preview_audio
from mm_gateway.schemas.audio import AudioUsage, UnifiedVoiceTask
from mm_gateway.server.app import create_app
from mm_gateway.tasks.supervisor import AsyncTaskSupervisor
from mm_gateway.tasks.voices import voices_path

MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00"
ALICE = {"authorization": "Bearer alice-token"}
BOB = {"authorization": "Bearer bob-token"}


class KeptVoices(SpeechDesignMixin, SpeechTaskMixin):
    name = "kept_voices"
    audio_models = ["kept-tts"]
    default_voice = "preset-default"

    def __init__(self, backend):
        super().__init__(backend)
        self.made, self.spoken = [], []
        self.release = asyncio.Event()

    @property
    def account(self):
        return self.backend.extra.get("__account_id", "default")

    async def _synthesize(self, request):
        self.spoken.append(request.native_voice_id)
        return [inline_audio(b"audio", "mp3")], AudioUsage(input_characters=len(request.text))

    async def _clone(self, request):
        self.made.append(request)
        return f"native-clone-{self.account}", False

    async def _design(self, request):
        self.made.append(request)
        if self.backend.extra.get("slow"):
            await self.release.wait()
        if self.backend.extra.get("fail"):
            raise RuntimeError("refused")
        return CreatedVoice(f"native-design-{self.account}", preview=preview_audio(MP3), voice_model="kept-tts",
                            usage=AudioUsage(input_characters=9))


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    """One gateway process after another on the same state file."""
    from mm_gateway import registry
    monkeypatch.setitem(registry._PROVIDER_CLASSES, "kept_voices", "KeptVoices")
    monkeypatch.setitem(sys.modules, "mm_gateway.providers.kept_voices", types.SimpleNamespace(KeptVoices=KeptVoices))

    def start(path=tmp_path / "data" / "voices.json", *, names=("voices",), pooled=False, **extra):
        backends = [BackendConfig(name=name, type="kept_voices", api_key="a", extra=dict(extra),
                                  credentials=[{"id": "first", "api_key": "a"}, {"id": "second", "api_key": "b"}]
                                  if pooled else []) for name in names]
        return create_app(Settings(
            backends=backends, keys=[KeyConfig(id="alice", key="alice-token"), KeyConfig(id="bob", key="bob-token")],
            poll_interval=0.001, voices_state_path=str(path) if path else None, management_config_path=None,
            catalog_models={"kept-tts": {"modality": "audio", "supports_voice_cloning": True,
                                         "supports_voice_design": True, "price": {"per_design": 0.3}}},
        ))
    return start


def running(app, headers=ALICE):
    return app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway", headers=headers)


def design(name="Narrator"):
    return {"input": [{"type": "text", "text": "A calm, warm adult narrator."}],
            "parameters": {"name": name, "preview_text": "Welcome back."}, "metadata": {"job": 7}}


def clone():
    return {"input": [{"type": "audio", "uri": "data:audio/wav;base64,AAAA"}], "parameters": {"name": "Mine"},
            "consent": {"granted": True}}


async def finished(client, location):
    for _ in range(300):
        body = (await client.get(location)).raise_for_status().json()
        if body["status"] in {"succeeded", "failed"}:
            return body
        await asyncio.sleep(0.002)
    raise AssertionError("task did not finish")


def saved_metric(result):
    return METRICS.counters["gateway_voices_saved_total"].get((("result", result),), 0)


async def test_voices_speak_after_a_restart_with_their_owner_metadata_and_replays(gateway, tmp_path):
    state = tmp_path / "data" / "voices.json"
    first = gateway()
    lifespan, client = running(first)
    async with lifespan, client:
        made = await client.post("/v1/voices/designs", json=design(), headers={"idempotency-key": "design-1"})
        before = await finished(client, made.headers["location"])
        cloned = await client.post("/v1/voices", json=clone())
        clone_id = (await finished(client, cloned.headers["location"]))["id"]
    assert before["status"] == "succeeded" and before["preview"]["mime_type"] == "audio/mpeg"

    # Private, complete, and without the preview's audio.
    assert stat.S_IMODE(state.stat().st_mode) == 0o600
    kept = {entry["record"]["task_id"]: entry for entry in json.loads(state.read_text())["voices"]}
    assert set(kept) == {before["id"], clone_id}
    assert kept[before["id"]]["voice"]["native_voice_id"] == "native-design-default"
    assert "preview" not in kept[before["id"]]["voice"]

    second = gateway()
    submitted = METRICS.counters["gateway_async_tasks_submitted_total"].copy()
    lifespan, client = running(second)
    async with lifespan, client:
        # Restoring is not work: nothing was submitted to a provider.
        assert METRICS.counters["gateway_async_tasks_submitted_total"] == submitted
        after = (await client.get(f"/v1/voices/{before['id']}")).json()
        assert after == {key: value for key, value in before.items() if key != "preview"}
        assert "native-design" not in json.dumps(after)
        listed = {voice["id"]: voice["kind"] for voice in (await client.get("/v1/voices")).json()["data"]}
        assert listed == {"default": "preset", before["id"]: "designed", clone_id: "cloned"}

        replay = await client.post("/v1/voices/designs", json=design(), headers={"idempotency-key": "design-1"})
        assert replay.headers["idempotency-replayed"] == "true" and replay.json()["id"] == before["id"]
        other = await client.post("/v1/voices/designs", json=design("Other"), headers={"idempotency-key": "design-1"})
        assert other.status_code == 409

        for voice in (before["id"], clone_id):
            spoken = await client.post("/v1/audio", json={"input": [{"type": "text", "text": "hi"}],
                                                          "parameters": {"voice": voice}})
            assert (await finished(client, spoken.headers["location"]))["status"] == "succeeded"
        provider = second.state.registry.audio_provider("voices")
        assert provider.spoken == ["native-design-default", "native-clone-default"] and provider.made == []

        assert (await client.get(f"/v1/voices/{before['id']}", headers=BOB)).status_code == 403
        refused = await client.post("/v1/audio", headers=BOB, json={"input": [{"type": "text", "text": "hi"}],
                                                                    "parameters": {"voice": before["id"]}})
        assert refused.status_code == 403


async def test_a_restored_voice_keeps_the_account_that_made_it(gateway):
    from mm_gateway.observability.selection import STORE
    STORE.clear()
    STORE.observe(backend="voices", account="first", model="kept-tts", modality="audio", outcome="failure",
                  latency_s=1, rate_limited=True)
    first = gateway(pooled=True)
    lifespan, client = running(first)
    async with lifespan, client:
        voice = await finished(client, (await client.post("/v1/voices", json=clone())).headers["location"])
    STORE.clear()  # The first account is preferred again.
    second = gateway(pooled=True)
    lifespan, client = running(second)
    async with lifespan, client:
        spoken = await client.post("/v1/audio", json={"input": [{"type": "text", "text": "hi"}],
                                                      "parameters": {"voice": voice["id"]}})
        assert (await finished(client, spoken.headers["location"]))["status"] == "succeeded"
        accounts = dict(second.state.registry.accounts_of("voices"))
        assert accounts["first"].spoken == [] and accounts["second"].spoken == ["native-clone-second"]
    STORE.clear()


async def test_only_ready_voices_are_kept(gateway, tmp_path):
    slow = gateway(slow=True)
    lifespan, client = running(slow)
    async with lifespan, client:
        making = (await client.post("/v1/voices/designs", json=design())).json()["id"]
    failing = gateway(fail=True)
    lifespan, client = running(failing)
    async with lifespan, client:
        assert (await client.get(f"/v1/voices/{making}")).status_code == 404
        failed = await client.post("/v1/voices/designs", json=design())
        assert (await finished(client, failed.headers["location"]))["status"] == "failed"
    assert not (tmp_path / "data" / "voices.json").exists()


async def test_a_voice_of_a_removed_backend_stays_in_the_file_until_the_backend_is_back(gateway, tmp_path):
    lifespan, client = running(gateway(names=("voices", "old")))
    async with lifespan, client:
        made = await client.post("/v1/voices", json={**clone(), "model": "kept-tts"})
        voice = await finished(client, made.headers["location"])
    owner = json.loads((tmp_path / "data" / "voices.json").read_text())["voices"][0]["record"]["provider"]
    left = "old" if owner == "voices" else "voices"
    lifespan, client = running(gateway(names=(left,)))
    async with lifespan, client:
        assert (await client.get(f"/v1/voices/{voice['id']}")).status_code == 403
        assert voice["id"] not in {v["id"] for v in (await client.get("/v1/voices")).json()["data"]}
        await finished(client, (await client.post("/v1/voices", json=clone())).headers["location"])
    lifespan, client = running(gateway(names=("voices", "old")))
    async with lifespan, client:
        assert (await client.get(f"/v1/voices/{voice['id']}")).json()["status"] == "succeeded"
        assert len((await client.get("/v1/voices")).json()["data"]) == 3


async def test_a_voice_that_cannot_be_written_works_until_the_restart(gateway, tmp_path):
    (tmp_path / "file").write_text("not a folder")
    before = saved_metric("failed")
    lifespan, client = running(gateway(tmp_path / "file" / "voices.json"))
    async with lifespan, client:
        voice = await finished(client, (await client.post("/v1/voices", json=clone())).headers["location"])
        spoken = await client.post("/v1/audio", json={"input": [{"type": "text", "text": "hi"}],
                                                      "parameters": {"voice": voice["id"]}})
        assert (await finished(client, spoken.headers["location"]))["status"] == "succeeded"
    assert saved_metric("failed") == before + 1
    assert 'gateway_voices_saved_total{result="failed"}' in render_prometheus()


async def test_a_later_write_saves_what_an_earlier_one_could_not(gateway, tmp_path, monkeypatch):
    from mm_gateway.tasks import voices
    write, failures = voices.atomic_write, [OSError("disk full")]

    def flaky(path, text):
        if failures:
            raise failures.pop()
        write(path, text)
    monkeypatch.setattr(voices, "atomic_write", flaky)
    lifespan, client = running(gateway())
    async with lifespan, client:
        ids = {(await finished(client, (await client.post("/v1/voices", json=clone())).headers["location"]))["id"]
               for _ in range(2)}
    kept = json.loads((tmp_path / "data" / "voices.json").read_text())["voices"]
    assert {entry["record"]["task_id"] for entry in kept} == ids


@pytest.mark.parametrize("content", ["", "{", '{"version": 2, "voices": []}', '{"voices": [{"record": {}}]}'])
def test_an_invalid_file_stops_the_start_and_is_left_alone(gateway, tmp_path, content):
    path = tmp_path / "voices.json"
    path.write_text(content)
    with pytest.raises(ConfigError, match="voices.json cannot be read"):
        gateway(path)
    assert path.read_text() == content


async def test_without_a_path_voices_last_as_long_as_the_process(gateway, tmp_path):
    lifespan, client = running(gateway(None))
    async with lifespan, client:
        voice = await finished(client, (await client.post("/v1/voices", json=clone())).headers["location"])
        assert (await client.get(f"/v1/voices/{voice['id']}")).status_code == 200
    lifespan, client = running(gateway(None))
    async with lifespan, client:
        assert (await client.get(f"/v1/voices/{voice['id']}")).status_code == 404
    assert list(tmp_path.iterdir()) == []


def test_the_file_is_beside_the_management_configuration_unless_named(monkeypatch, tmp_path):
    for name in ("MANAGEMENT_CONFIG_PATH", "VOICES_STATE_PATH"):
        monkeypatch.delenv(name, raising=False)
    assert voices_path(Settings()) is None
    monkeypatch.setenv("MANAGEMENT_CONFIG_PATH", str(tmp_path / "management.json"))
    assert voices_path(Settings()) == tmp_path / "voices.json"
    monkeypatch.setenv("VOICES_STATE_PATH", str(tmp_path / "elsewhere.json"))
    assert voices_path(Settings()) == tmp_path / "elsewhere.json"
    config = tmp_path / "gateway.yaml"
    config.write_text(f"voices:\n  state_path: {tmp_path / 'yaml.json'}\n")
    assert voices_path(Settings.from_file(str(config))) == tmp_path / "yaml.json"


async def test_only_a_finished_task_can_be_restored():
    supervisor = AsyncTaskSupervisor[UnifiedVoiceTask]("audio", poll_interval=0.001)
    task = UnifiedVoiceTask(task_id="t", provider="p", model="m", name="n", status="running")
    with pytest.raises(ValueError, match="finished"):
        supervisor.restore(provider="p", task=task)
    supervisor.restore(provider="p", task=task.model_copy(update={"status": "succeeded"}))
    assert supervisor.snapshot("t", provider="p").status == "succeeded"
    await supervisor.aclose()
