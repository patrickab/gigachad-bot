"""In-memory stand-ins for the stores, sandbox and LLM client that tests share."""

from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
import dataclasses
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from typing import Any

from agent_sandbox import SandboxInvocation, SandboxManifest, SandboxRun, StreamEvent, WorkspaceArchive
from agent_sandbox.manifest import MANIFEST_SCHEMA_VERSION, Execution, Outputs, PiSessionState, WorkspaceRef

from config import TEST_MODEL
from lib import sandbox_plot, tools
from lib.agent_sandbox_adapter import SandboxScriptError
from lib.data_store import Entry, Revision, StorageConflictError, StorageNotFoundError
from lib.repository_index import Repository
from lib.sandbox_service import SandboxRuntimeState, SandboxService, SandboxToolResult, write_temp_tar
from lib.tool_context import ToolContext, ToolOptions


class RecordingScope:
    """`UserScope` stand-in that keeps every recorded change."""

    def __init__(self) -> None:
        self.changes: list[dict] = []

    @contextmanager
    def connection(self):
        yield SimpleNamespace(transaction=nullcontext)

    def record(self, connection, **change) -> None:
        self.changes.append(change)


class MemoryDataStore:
    """Document store over a dict: revisions are content hashes and enforced, listing ignores depth."""

    def __init__(self) -> None:
        self._documents: dict[str, bytes] = {}
        self._modified: dict[str, datetime] = {}

    def read_bytes(self, key: str) -> tuple[bytes, Revision]:
        try:
            content = self._documents[key]
        except KeyError as exc:
            raise StorageNotFoundError(key) from exc
        return content, Revision(hashlib.sha256(content).hexdigest())

    def read_many(self, keys: Iterable[str]) -> dict[str, tuple[bytes, Revision]]:
        return {key: self.read_bytes(key) for key in keys if key in self._documents}

    def write_bytes(
        self, key: str, content: bytes, *, expected: Revision | None = None, meta: dict[str, Any] | None = None
    ) -> Revision:
        del meta
        if expected is not None and (key not in self._documents or self.read_bytes(key)[1] != expected):
            raise StorageConflictError(key)
        self._documents[key] = content
        self._modified[key] = datetime.now(UTC)
        return Revision(hashlib.sha256(content).hexdigest())

    def apply(
        self, writes: list[tuple[str, bytes, Revision | None]], deletes: list[str], *, meta: dict[str, dict[str, Any]] | None = None
    ) -> list[Revision]:
        del meta
        for key, _content, expected in writes:
            if expected is not None and (key not in self._documents or self.read_bytes(key)[1] != expected):
                raise StorageConflictError(key)
        revisions = [self.write_bytes(key, content, expected=expected) for key, content, expected in writes]
        for key in deletes:
            self.delete(key)
        return revisions

    def list(self, prefix: str = "", *, recursive: bool = False) -> list[Entry]:
        del recursive
        scope = f"{prefix}/" if prefix else ""
        return [
            Entry(key=key, is_dir=False, size=len(value), modified=self._modified.get(key))
            for key, value in self._documents.items()
            if key.startswith(scope)
        ]

    def exists(self, key: str) -> bool:
        return key in self._documents

    def is_file(self, key: str) -> bool:
        return key in self._documents

    def mkdir(self, key: str) -> None:
        del key

    def delete(self, key: str, *, recursive: bool = False) -> None:
        del recursive
        for existing in [k for k in self._documents if k == key or k.startswith(f"{key}/")]:
            del self._documents[existing]


class MemoryRepositoryStore:
    """`repository_index.RepositoryStore` in a list."""

    def __init__(self) -> None:
        self.repositories: list[Repository] = []

    def load(self) -> list[Repository]:
        return list(self.repositories)

    def replace(self, repositories: list[Repository]) -> tuple[int, int]:
        old, new = {r.name for r in self.repositories}, {r.name for r in repositories}
        self.repositories = list(repositories)
        return len(new - old), len(old - new)

    def add(self, repository: Repository) -> None:
        self.repositories = [r for r in self.repositories if r.name != repository.name] + [repository]


@dataclass
class StoredAsset:
    logical_path: str
    content: bytes
    kind: str
    mime: str | None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


class MemoryAssetStore:
    """Asset store over a dict keyed by logical path, recording every key it is asked to read."""

    def __init__(self) -> None:
        self.assets: dict[str, StoredAsset] = {}
        self.read_keys: list[str] = []

    def read(self, key: str) -> StoredAsset:
        self.read_keys.append(key)
        try:
            return self.assets[key]
        except KeyError as exc:
            raise StorageNotFoundError(key) from exc

    def stat(self, key: str) -> StoredAsset | None:
        return self.assets.get(key)

    def list(self, prefix: str = "", *, kind: str | None = None) -> list[StoredAsset]:
        return [asset for key, asset in self.assets.items() if key.startswith(prefix) and kind in (None, asset.kind)]

    def write(self, kind: str, key: str, content: bytes, *, mime: str | None = None) -> StoredAsset:
        self.assets[key] = StoredAsset(key, content, kind, mime)
        return self.assets[key]

    def delete(self, key: str) -> None:
        self.assets.pop(key, None)

    def mirror(self, asset: StoredAsset, root: Path) -> None:
        """Nextcloud mirroring is out of scope for in-memory tests."""


class MirroringAssets(MemoryAssetStore):
    """Writes mirrors to disk like `AssetStore.mirror`."""

    def mirror(self, asset, root):
        path = root.joinpath(*asset.logical_path.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(asset.content)
        return path


class SandboxServiceStub:
    """Sandbox facade that answers tool runs from canned output and records every call."""

    def __init__(
        self,
        stdout: str = "",
        script_stdout: str | None = None,
        invoke_result: SandboxToolResult | None = None,
    ) -> None:
        self.model = TEST_MODEL
        self.stdout = stdout
        self.script_stdout = script_stdout
        self.invoke_result = invoke_result
        self.calls: list[dict[str, Any]] = []
        self.scripts: list[str] = []

    async def invoke(self, **kwargs: Any) -> SandboxToolResult:
        self.calls.append(kwargs)
        return self.invoke_result or SandboxToolResult(
            status="completed", summary="hidden transcript", manifest_id="manifest", workspace_changed=True
        )

    async def run_script(self, script: str, **_kwargs: Any) -> str:
        self.scripts.append(script)
        if self.script_stdout is None:
            raise SandboxScriptError("ModuleNotFoundError: no such module")
        return self.script_stdout

    def output_texts(self, _result: SandboxToolResult, media_type: str) -> tuple[str, ...]:
        assert media_type == sandbox_plot.PLOTLY_MEDIA_TYPE
        return (self.stdout,)


class FakeSandboxRunner:
    """Produce native sandbox leases without requiring Docker."""

    def __init__(self) -> None:
        self.calls: list[SandboxInvocation] = []
        self.scripts: list[str] = []

    async def run_script(self, script: str, *, profile: str, interpreter: str, timeout: float) -> str:
        """Echo a minimal Plotly figure so plot flows work without Docker."""
        del profile, interpreter, timeout
        self.scripts.append(script)
        return json.dumps({"data": [{"type": "scatter", "x": [1, 2], "y": [1, 2]}], "layout": {}})

    async def run(self, invocation: SandboxInvocation) -> SandboxRun:
        self.calls.append(invocation)
        prompt = invocation.task.prompt
        workspace_bytes = tar_archive(f"> {prompt}\n".encode())
        workspace_sha256 = hashlib.sha256(workspace_bytes).hexdigest()
        summary = f"Updated the workspace for: {prompt[:200]}"
        return SandboxRun(
            status="completed",
            summary=summary,
            next_manifest=native_manifest(
                f"{invocation.run_id}-{workspace_sha256[:16]}",
                workspace_sha256,
                run_id=invocation.run_id,
                profile=invocation.profile_name,
            ),
            outputs=(StreamEvent(name="stdout", text=summary),),
            workspace_changed=invocation.workspace is None or invocation.workspace.sha256 != workspace_sha256,
            workspace=WorkspaceArchive(write_temp_tar(workspace_bytes, "gigachad-sandbox-fake-"), workspace_sha256),
        )


def memory_sandbox_service(
    runner: Any = None,
    *,
    data_store: MemoryDataStore | None = None,
    assets: MemoryAssetStore | None = None,
    runtime: SandboxRuntimeState | None = None,
    slot_prefix: str = "",
) -> SandboxService:
    """A real ``SandboxService`` over in-memory stores, running ``FakeSandboxRunner`` unless given a runner."""
    return SandboxService(
        data_store=data_store or MemoryDataStore(),
        asset_store=assets or MemoryAssetStore(),
        runner=runner or FakeSandboxRunner(),
        runtime_state=runtime or SandboxRuntimeState(),
        model=TEST_MODEL,
        slot_prefix=slot_prefix,
    )


def tar_archive(content: bytes) -> bytes:
    """A tar holding one ``workspace.txt`` with *content*."""
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
        member = tarfile.TarInfo("workspace.txt")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    return archive_bytes.getvalue()


def native_manifest(
    manifest_id: str,
    sha256: str,
    *,
    run_id: str | None = None,
    snapshot_asset_id: str | None = None,
    profile: str = "gigachad",
) -> SandboxManifest:
    """A completed native manifest whose workspace has *sha256*, with one Pi session and no outputs."""
    return SandboxManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        manifest_id=manifest_id,
        profile=profile,
        runtime_fingerprint="test",
        workspace=WorkspaceRef(snapshot_asset_id=snapshot_asset_id, sha256=sha256),
        outputs=Outputs(events_asset_id=None, artifacts=()),
        pi_sessions={"main": PiSessionState(session_id="main", state_asset_id=None)},
        execution=Execution(run_id=run_id or manifest_id, status="completed", exit_code=0, created_at=""),
    )


def text_chunk(text: str) -> SimpleNamespace:
    """A streamed provider chunk carrying answer text."""
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))], usage=None)


def tool_chunk(index: int, call_id: str, name: str | None, arguments: str) -> SimpleNamespace:
    """A streamed provider chunk carrying (a fragment of) one tool call."""
    call = SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[call]))], usage=None)


def usage_chunk(total: int) -> SimpleNamespace:
    """A streamed provider chunk carrying only token usage."""
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=total, completion_tokens=0, total_tokens=total), choices=[])


async def collect_tool_turn(**overrides: Any) -> list[tuple[str, Any]]:
    """Run one ``stream_chat_with_tools`` turn (with ``completions.stream`` faked by the caller) and return its events."""
    context_fields: dict[str, Any] = {"model": TEST_MODEL, "user_msg": "who won?", "opts": ToolOptions()}
    turn_kwargs: dict[str, Any] = {"system_prompt": "be terse", "enabled": ["web_search"]}
    field_names = {field.name for field in dataclasses.fields(ToolContext)}
    for name, value in overrides.items():
        if name in field_names:
            context_fields[name] = tuple(value) if name == "history" else value
        else:
            turn_kwargs[name] = value
    context = ToolContext(**context_fields)
    return [event async for event in tools.stream_chat_with_tools(context, **turn_kwargs)]
