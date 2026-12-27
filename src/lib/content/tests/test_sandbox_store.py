from agent_sandbox import SandboxManifest, manifest_to_dict
from agent_sandbox.manifest import MANIFEST_SCHEMA_VERSION, Artifact, Execution, Outputs, PiSessionState, WorkspaceRef
import pytest

from lib.content.sandbox_store import SandboxStore
from lib.storage.data_store import DataStore
from lib.storage.json_docs import JsonDocs
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import (
    DEFAULT_SANDBOX_SCOPE,
    sandbox_asset,
    sandbox_manifest,
    sandbox_prefix,
    sandbox_run,
)
from tests.support.database import (  # noqa: F401
    CountingScope,
    clean_database_fixture,
    data_store_fixture,
    database_url_fixture,
    postgres_pool_fixture,
)


@pytest.fixture
def sandbox_store(data_store: DataStore) -> SandboxStore:
    return SandboxStore(data_store)


def _manifest(
    manifest_id: str,
    workspace_sha256: str,
    *,
    session_sha256: str | None = None,
    events_sha256: str | None = None,
    artifacts: tuple[tuple[str, str], ...] = (),
) -> SandboxManifest:
    return SandboxManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        manifest_id=manifest_id,
        profile="gigachad",
        runtime_fingerprint="test",
        workspace=WorkspaceRef(snapshot_asset_id=sandbox_asset(workspace_sha256), sha256=workspace_sha256),
        outputs=Outputs(
            events_asset_id=sandbox_asset(events_sha256) if events_sha256 else None,
            artifacts=tuple(Artifact(asset_id=sandbox_asset(sha256), mime_type=media_type) for sha256, media_type in artifacts),
        ),
        pi_sessions={"main": PiSessionState(session_id="main", state_asset_id=sandbox_asset(session_sha256))}
        if session_sha256
        else {},
        execution=Execution(run_id="run-1", status="completed", exit_code=0, created_at=""),
    )


def _put_manifest(data_store: DataStore, chat_id: str, manifest: SandboxManifest, scope: str = DEFAULT_SANDBOX_SCOPE) -> None:
    """Store *manifest* under its own ID, as a checkpoint would."""
    JsonDocs(data_store).write(sandbox_manifest(chat_id, manifest.manifest_id, scope), manifest_to_dict(manifest))


def test_referenced_chat_shas_collects_manifest_categories_and_older_run_outputs(
    sandbox_store: SandboxStore, data_store: DataStore
):
    chat_id = "chat-assets-1"
    manifest1 = _manifest(
        "assets-one",
        "a" * 64,
        session_sha256="b" * 64,
        events_sha256="c" * 64,
        artifacts=(("d" * 64, "image/png"),),
    )
    _put_manifest(data_store, chat_id, manifest1)
    _put_manifest(data_store, chat_id, _manifest("assets-two", "e" * 64))

    JsonDocs(data_store).write(
        sandbox_run(chat_id, "older-run-only-output"),
        {
            "manifest_id": manifest1.manifest_id,
            "result": {"outputs": [{"mime_bundle": {"image/png": {"sha256": "f" * 64, "asset_path": sandbox_asset("f" * 64)}}}]},
        },
    )

    shas = sandbox_store.referenced_chat_shas(chat_id)

    assert shas == {character * 64 for character in "abcdef"}


def test_referenced_shas_preserves_shared_assets_across_chats(sandbox_store: SandboxStore, data_store: DataStore):
    chat_a = "chat-a"
    chat_b = "chat-b"

    _put_manifest(data_store, chat_a, _manifest("shared-a", "a" * 64))
    _put_manifest(data_store, chat_b, _manifest("shared-b", "a" * 64))
    _put_manifest(data_store, chat_b, _manifest("other", "b" * 64))

    assert sandbox_store.referenced_shas() == {"a" * 64, "b" * 64}
    assert sandbox_store.referenced_shas(exclude_chat_id=chat_a, exclude_scope="workspace") == {"a" * 64, "b" * 64}
    assert sandbox_store.referenced_shas(exclude_chat_id=chat_b, exclude_scope="workspace") == {"a" * 64}


def test_referenced_shas_excludes_only_the_named_scope(sandbox_store: SandboxStore, data_store: DataStore):
    chat_id = "chat-scopes"
    _put_manifest(data_store, chat_id, _manifest("workspace", "a" * 64))
    _put_manifest(data_store, chat_id, _manifest("plot", "b" * 64), scope="sandbox_plot")

    assert sandbox_store.referenced_shas(exclude_chat_id=chat_id, exclude_scope="workspace") == {"b" * 64}
    assert sandbox_store.referenced_shas(exclude_chat_id=chat_id) == set()


def test_referenced_shas_reads_every_record_in_one_query(data_store: PostgresDataStore):
    for index in range(10):
        _put_manifest(data_store, f"chat-{index}", _manifest(f"m{index}", f"{index:064x}"))
    scope = CountingScope(data_store._scope.pool, data_store._scope.user_id)

    shas = SandboxStore(PostgresDataStore(scope)).referenced_shas(exclude_chat_id="chat-0")

    assert shas == {f"{index:064x}" for index in range(1, 10)}
    assert scope.counts["statements"] == 2


def test_delete_chat_state_removes_all_records_and_returns_shas(sandbox_store: SandboxStore, data_store: DataStore):
    _put_manifest(data_store, "gone", _manifest("one", "a" * 64))
    JsonDocs(data_store).write(sandbox_run("gone", "run-1"), {"status": "completed"})
    _put_manifest(data_store, "stays", _manifest("two", "b" * 64))

    assert sandbox_store.delete_chat_state("gone") == {"a" * 64}
    assert sandbox_store.referenced_shas() == {"b" * 64}
    assert not JsonDocs(data_store).list(sandbox_prefix("gone", DEFAULT_SANDBOX_SCOPE))


def test_delete_chat_state_idempotent_on_missing_chat(sandbox_store: SandboxStore):
    chat_id = "chat-never-existed"

    assert sandbox_store.delete_chat_state(chat_id) == set()
    assert sandbox_store.delete_chat_state(chat_id) == set()
