from dataclasses import asdict

from agent_sandbox import SandboxManifest, manifest_to_dict
from agent_sandbox.manifest import MANIFEST_SCHEMA_VERSION, Artifact, Execution, Outputs, PiSessionState, WorkspaceRef
import pytest

from lib.content.sandbox_store import RunRecord, SandboxStore
from lib.storage.data_store import DataStore, StorageNotFoundError
from lib.storage.json_docs import JsonDocs
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import (
    DEFAULT_SANDBOX_SCOPE,
    sandbox_asset,
    sandbox_manifest,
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


def test_new_writes_use_native_manifest_mapping(sandbox_store: SandboxStore, data_store: DataStore) -> None:
    chat_id = "chat-native-write"
    manifest = _manifest("native-write", "a" * 64)
    record = RunRecord(tool_call_id="call-1", status="completed", started_at=1.0)

    sandbox_store.checkpoint(chat_id, manifest=manifest, runs={"call-1": record}, latest_run_id="call-1")
    persisted = JsonDocs(data_store).read(sandbox_manifest(chat_id, manifest.manifest_id))

    assert sandbox_store.read_active(chat_id).manifest_id == manifest.manifest_id
    assert persisted == manifest_to_dict(manifest)


def test_native_manifest_id_must_match_its_storage_path(sandbox_store: SandboxStore, data_store: DataStore) -> None:
    chat_id = "chat-native-path"
    manifest = _manifest("native-embedded-id", "a" * 64)
    JsonDocs(data_store).write(sandbox_manifest(chat_id, "native-path-id"), manifest_to_dict(manifest))

    with pytest.raises(ValueError, match="storage path"):
        sandbox_store.read_manifest(chat_id, "native-path-id")


def test_checkpoint_without_latest_run_writes_only_other_runs(sandbox_store: SandboxStore):
    other = RunRecord(tool_call_id="other", status="completed", started_at=2.0)

    sandbox_store.checkpoint(
        "chat-no-latest",
        manifest=_manifest("no-latest", "a" * 64),
        runs={other.tool_call_id: other},
        latest_run_id="missing",
    )

    assert sandbox_store.read_run("chat-no-latest", "other") == other
    assert sandbox_store.read_active("chat-no-latest") is None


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
        asdict(
            RunRecord(
                tool_call_id="older-run-only-output",
                status="completed",
                started_at=1000.0,
                finished_at=1010.0,
                manifest_id=manifest1.manifest_id,
                result={
                    "outputs": [
                        {
                            "display_id": "img-1",
                            "title": "Image",
                            "text": None,
                            "mime_bundle": {
                                "image/png": {
                                    "sha256": "f" * 64,
                                    "media_type": "image/png",
                                    "size_bytes": 300,
                                    "asset_path": sandbox_asset("f" * 64),
                                }
                            },
                        }
                    ]
                },
            )
        ),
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


def test_delete_chat_state_removes_all_records_and_returns_shas(sandbox_store: SandboxStore):
    chat_id = "chat-delete-1"
    manifest = _manifest("delete-manifest", "a" * 64)
    manifest_id = manifest.manifest_id
    record = RunRecord(tool_call_id="run-1", status="completed", started_at=1000.0, finished_at=1010.0)
    sandbox_store.checkpoint(chat_id, manifest=manifest, runs={"run-1": record}, latest_run_id="run-1")

    shas = sandbox_store.delete_chat_state(chat_id)
    assert shas == {"a" * 64}

    assert sandbox_store.read_active(chat_id) is None
    with pytest.raises(StorageNotFoundError):
        sandbox_store.read_manifest(chat_id, manifest_id)
    assert sandbox_store.read_run(chat_id, "run-1") is None


def test_delete_chat_state_idempotent_on_missing_chat(sandbox_store: SandboxStore):
    chat_id = "chat-never-existed"

    assert sandbox_store.delete_chat_state(chat_id) == set()
    assert sandbox_store.delete_chat_state(chat_id) == set()
