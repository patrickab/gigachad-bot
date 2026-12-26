from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
import threading

import pytest

from config import TEST_MODEL
from lib.assistant.sandbox_service import PROMPT_MAX_LEN, SandboxRuntimeState, SandboxService
from lib.content.chat_store import ChatStore
from lib.content.sandbox_store import ActivePointer, SandboxStore
from lib.storage.asset_store import AssetStore, StorageNotFoundError
from lib.storage.changes import UserScope
from lib.storage.json_docs import JsonDocs
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import sandbox_active, sandbox_asset, sandbox_manifest
from tests.support.assistant import FakeSandboxRunner
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401

# The model id is caller-supplied configuration; these tests only check it is forwarded.
SANDBOX_MODEL = TEST_MODEL


@pytest.fixture
def user_id(postgres_pool, clean_database) -> str:
    return str(create_user(postgres_pool))


@pytest.fixture
def data_store(postgres_pool, user_id) -> PostgresDataStore:
    return PostgresDataStore(UserScope(postgres_pool, user_id))


@pytest.fixture
def asset_store(postgres_pool, user_id) -> AssetStore:
    return AssetStore(UserScope(postgres_pool, user_id))


@pytest.fixture
def runner() -> FakeSandboxRunner:
    return FakeSandboxRunner()


@pytest.fixture
def sandbox_service(data_store, asset_store, runner) -> SandboxService:
    return SandboxService(
        data_store=data_store,
        asset_store=asset_store,
        runner=runner,
        runtime_state=SandboxRuntimeState(),
        model=SANDBOX_MODEL,
        profile="gigachad",
        slot_prefix="test-prefix",
    )


async def test_a_runs_workspace_and_outputs_are_stored_when_it_returns(sandbox_service, asset_store, data_store, runner):
    chat_id = "chat-first-invoke"
    result = await sandbox_service.invoke(chat_id=chat_id, tool_call_id="tool-call-1", prompt="Create a workspace")

    assert result.status == "completed"
    assert result.manifest_id is not None
    output = result.outputs[0]
    assert asset_store.read(output.mime_bundle["text/plain"]["asset_path"]).content == output.text.encode("utf-8")
    active = SandboxStore(data_store).read_active(chat_id)
    assert active is not None
    assert active.manifest_id == result.manifest_id
    manifest = SandboxStore(data_store).read_manifest(chat_id, active.manifest_id)
    assert manifest.workspace is not None
    assert asset_store.read(sandbox_asset(manifest.workspace.sha256)).content

    resumed = await sandbox_service.invoke(chat_id=chat_id, tool_call_id="tool-call-2", prompt="Resume the workspace")
    prior_manifest = runner.calls[-1].active_manifest
    assert prior_manifest is not None
    assert prior_manifest.manifest_id == result.manifest_id
    assert resumed.manifest_id != result.manifest_id


async def test_retired_omp_manifest_fails_as_an_invalid_manifest(sandbox_service, data_store):
    """Version-1 (OMP) manifests are no longer read: the run fails as for any invalid manifest."""
    chat_id = "chat-omp-era"
    workspace_sha256 = "a" * 64
    manifest_id = "omp-era-manifest"
    JsonDocs(data_store).write(
        sandbox_manifest(chat_id, manifest_id),
        {
            "schema_version": 1,
            "manifest_id": manifest_id,
            "profile": "gigachad",
            "runtime_fingerprint": "omp-era",
            "workspace": {"snapshot_asset_id": sandbox_asset(workspace_sha256), "sha256": workspace_sha256},
            "outputs": {"events_asset_id": None, "artifacts": []},
            "omp_sessions": {"main": {"session_id": "main", "state_asset_id": None}},
            "execution": {"run_id": "omp-run", "status": "completed", "exit_code": 0, "created_at": ""},
        },
    )
    JsonDocs(data_store).write(sandbox_active(chat_id), asdict(ActivePointer(manifest_id=manifest_id, updated_at=1.0)))

    result = await sandbox_service.invoke(chat_id=chat_id, tool_call_id="pi-call", prompt="Continue")

    assert result.status == "failed"
    assert result.error == "invalid_manifest"


async def test_tool_scopes_keep_their_workspaces_independent(sandbox_service, data_store, runner):
    chat_id = "chat-scopes"
    await sandbox_service.invoke(chat_id=chat_id, tool_call_id="shared-call", prompt="workspace", scope="workspace_agent")
    await sandbox_service.invoke(chat_id=chat_id, tool_call_id="shared-call", prompt="plot", scope="sandbox_plot")
    await sandbox_service.invoke(chat_id=chat_id, tool_call_id="workspace-next", prompt="again", scope="workspace_agent")
    await sandbox_service.invoke(chat_id=chat_id, tool_call_id="plot-next", prompt="again", scope="sandbox_plot")

    workspace_prior = runner.calls[-2].active_manifest
    plot_prior = runner.calls[-1].active_manifest
    assert workspace_prior is not None and workspace_prior.workspace is not None
    assert plot_prior is not None and plot_prior.workspace is not None

    assert SandboxStore(data_store, scope="workspace_agent").read_active(chat_id) is not None
    assert SandboxStore(data_store, scope="sandbox_plot").read_active(chat_id) is not None

    await sandbox_service.delete_chat_state(chat_id=chat_id)
    assert SandboxStore(data_store, scope="workspace_agent").read_active(chat_id) is None
    assert SandboxStore(data_store, scope="sandbox_plot").read_active(chat_id) is None


async def test_idempotent_invoke_same_tool_call_id(sandbox_service, runner):
    chat_id = "chat-idempotent"
    tool_call_id = "tool-call-same"
    prompt = "Same prompt twice"

    result_1 = await sandbox_service.invoke(chat_id=chat_id, tool_call_id=tool_call_id, prompt=prompt)
    result_2 = await sandbox_service.invoke(chat_id=chat_id, tool_call_id=tool_call_id, prompt=prompt)

    assert len(runner.calls) == 1
    assert result_1 == result_2


@pytest.mark.parametrize(
    ("prompt", "message"),
    [
        pytest.param("", "prompt must not be empty", id="empty"),
        pytest.param("   \n\t  ", "prompt must not be empty", id="blank"),
        pytest.param("x" * (PROMPT_MAX_LEN + 1), f"prompt exceeds {PROMPT_MAX_LEN} characters", id="overlong"),
    ],
)
async def test_an_empty_or_overlong_prompt_raises(sandbox_service, prompt, message):
    with pytest.raises(ValueError, match=message):
        await sandbox_service.invoke(chat_id="chat-bad-prompt", tool_call_id="tool-call-bad-prompt", prompt=prompt)


async def test_delete_chat_state_removes_active_pointer_and_assets(sandbox_service, asset_store, data_store):
    chat_id = "chat-to-delete"
    tool_call_id = "tool-call-delete"
    prompt = "Create then delete"

    result = await sandbox_service.invoke(chat_id=chat_id, tool_call_id=tool_call_id, prompt=prompt)
    assert result.manifest_id is not None

    asset_paths = []
    for output in result.outputs:
        for _media_type, ref in output.mime_bundle.items():
            asset_paths.append(ref["asset_path"])

    for path in asset_paths:
        asset = asset_store.read(path)
        assert asset.content is not None

    await sandbox_service.delete_chat_state(chat_id=chat_id)

    store = SandboxStore(data_store)
    active = store.read_active(chat_id)
    assert active is None

    for path in asset_paths:
        with pytest.raises(StorageNotFoundError):
            asset_store.read(path)


async def test_delete_chat_state_preserves_shared_assets(sandbox_service, asset_store, data_store):
    chat_id_1 = "chat-shared-1"
    chat_id_2 = "chat-shared-2"
    tool_call_id = "tool-call-shared"
    prompt = "Identical prompt"

    result_1 = await sandbox_service.invoke(chat_id=chat_id_1, tool_call_id=tool_call_id, prompt=prompt)
    assert result_1.manifest_id is not None

    result_2 = await sandbox_service.invoke(chat_id=chat_id_2, tool_call_id=tool_call_id, prompt=prompt)
    assert result_2.manifest_id is not None

    asset_paths_1 = set()
    for output in result_1.outputs:
        for _media_type, ref in output.mime_bundle.items():
            asset_paths_1.add(ref["asset_path"])

    asset_paths_2 = set()
    for output in result_2.outputs:
        for _media_type, ref in output.mime_bundle.items():
            asset_paths_2.add(ref["asset_path"])

    assert asset_paths_1 == asset_paths_2

    await sandbox_service.delete_chat_state(chat_id=chat_id_1)

    store = SandboxStore(data_store)
    assert store.read_active(chat_id_2) is not None

    for path in asset_paths_1:
        asset = asset_store.read(path)
        assert asset.content is not None


async def test_a_store_failure_while_saving_a_run_is_a_failed_result(sandbox_service, asset_store):
    def failing_write(*args, **kwargs):
        raise RuntimeError("database is down")

    asset_store.write = failing_write

    result = await sandbox_service.invoke(chat_id="chat-store-fail", tool_call_id="tool-call-store-fail", prompt="Save me")

    assert result.status == "failed"
    assert result.error == "runner_error"


async def test_a_cancelled_call_holds_the_locks_until_its_save_ends(sandbox_service, monkeypatch):
    saving, release = threading.Event(), threading.Event()
    persist_run = sandbox_service._persist_run

    def slow_persist_run(*args):
        saving.set()
        release.wait(5)
        persist_run(*args)

    monkeypatch.setattr(sandbox_service, "_persist_run", slow_persist_run)
    call = asyncio.create_task(sandbox_service.invoke(chat_id="chat-cancel-save", tool_call_id="tool-call-cancel", prompt="Save me"))
    await asyncio.to_thread(saving.wait, 5)
    call.cancel()
    await asyncio.sleep(0.05)

    assert sandbox_service._runtime.assets_lock.locked()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert not sandbox_service._runtime.assets_lock.locked()


async def test_a_stored_figure_goes_with_the_last_chat_that_shows_it(sandbox_service, data_store, asset_store) -> None:
    figure = {"data": [{"type": "bar"}]}
    key = await sandbox_service.store_figure(figure)
    assert await sandbox_service.store_figure(figure) == key
    assert json.loads(asset_store.read(key).content) == figure

    shown = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "name": "sandbox_plot", "detail": {"figureAsset": key}}]}
    ChatStore(data_store=data_store).save("c.json", {"chat_id": "c", "messages": [shown]})
    sha256 = key.rsplit("/", 1)[1]
    await sandbox_service.delete_unused_assets({sha256})
    assert asset_store.stat(key) is not None

    ChatStore(data_store=data_store).delete("c.json")
    await sandbox_service.delete_unused_assets({sha256})
    assert asset_store.stat(key) is None
