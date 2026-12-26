"""Stand-ins for the sandbox of the plain chat's tools, and one turn of these tools (package assistant)."""

import dataclasses
import hashlib
import io
import tarfile
from typing import Any

from agent_sandbox import SandboxInvocation, SandboxManifest, SandboxRun, StreamEvent, WorkspaceArchive
from agent_sandbox.manifest import MANIFEST_SCHEMA_VERSION, Execution, Outputs, PiSessionState, WorkspaceRef

from config import TEST_MODEL
from lib.assistant import sandbox_plot, tools
from lib.assistant.agent_sandbox_adapter import SandboxScriptError
from lib.assistant.sandbox_service import SandboxRuntimeState, SandboxService, SandboxToolResult, write_temp_tar
from lib.assistant.tool_context import ToolContext, ToolOptions
from tests.support.stores import MemoryAssetStore, MemoryDataStore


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
        self.figures: list[dict[str, Any]] = []

    async def store_figure(self, figure: dict[str, Any]) -> str:
        self.figures.append(figure)
        return f"sandbox/assets/{len(self.figures):064x}"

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
