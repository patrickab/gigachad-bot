"""Records older chats keep of the retired workspace agent's runs: tells which assets they use, deletes them with their chat."""

from __future__ import annotations

from contextlib import suppress
import re
from typing import Any

from agent_sandbox import SandboxManifest, manifest_from_dict

from lib.storage.data_store import DataStore, StorageNotFoundError
from lib.storage.json_docs import JsonDocs
from lib.storage.storage_namespace import (
    DEFAULT_SANDBOX_SCOPE,
    SANDBOX,
    parse_sandbox_key,
    sandbox_manifest_prefix,
    sandbox_prefix,
    sandbox_run_prefix,
    sandbox_scope,
)

_ASSET_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _asset_sha(asset_id: str | None) -> str | None:
    if asset_id is None:
        return None
    prefix = f"{SANDBOX}/assets/"
    if not asset_id.startswith(prefix) or not _ASSET_SHA256.fullmatch(asset_id.removeprefix(prefix)):
        raise ValueError("sandbox manifest asset IDs must use Gigachad content-addressed storage")
    return asset_id.removeprefix(prefix)


def _validate_workspace_binding(manifest: SandboxManifest) -> None:
    workspace_sha256 = _asset_sha(manifest.workspace.snapshot_asset_id)
    if workspace_sha256 != manifest.workspace.sha256:
        raise ValueError("sandbox manifest workspace must bind its Gigachad content-addressed snapshot")


def manifest_asset_shas(manifest: SandboxManifest) -> set[str]:
    """The hashes of all assets *manifest* names. Raises `ValueError` when one is not stored by this app."""
    _validate_workspace_binding(manifest)
    asset_ids = (
        manifest.workspace.snapshot_asset_id,
        *(session.state_asset_id for session in manifest.pi_sessions.values()),
        manifest.outputs.events_asset_id,
        *(artifact.asset_id for artifact in manifest.outputs.artifacts),
    )
    return {sha256 for asset_id in asset_ids if (sha256 := _asset_sha(asset_id)) is not None}


def _decode_manifest(data: dict[str, Any]) -> SandboxManifest:
    manifest = manifest_from_dict(data)
    manifest_asset_shas(manifest)
    return manifest


class SandboxStore:
    def __init__(self, data_store: DataStore, *, scope: str = DEFAULT_SANDBOX_SCOPE) -> None:
        self._docs = JsonDocs(data_store)
        self._scope = sandbox_scope(scope)

    def _records_shas(self, kinds: dict[str, str]) -> set[str]:
        """Hashes of the assets the records at *kinds* name, given as `{key: "manifests" | "runs"}`."""
        shas: set[str] = set()
        for key, data in self._docs.read_many(kinds).items():
            if not isinstance(data, dict):
                continue
            if kinds[key] == "runs":
                outputs = (data.get("result") or {}).get("outputs", [])
                shas |= {ref["sha256"] for output in outputs for ref in output.get("mime_bundle", {}).values()}
                continue
            with suppress(ValueError):
                shas |= manifest_asset_shas(_decode_manifest(data))
        return shas

    def referenced_chat_shas(self, chat_id: str) -> set[str]:
        """Hashes of the assets this chat's records in this store's scope name."""
        kinds: dict[str, str] = {}
        for kind, prefix in (("manifests", sandbox_manifest_prefix), ("runs", sandbox_run_prefix)):
            kinds.update((entry.key, kind) for entry in self._docs.list(prefix(chat_id, self._scope)) if not entry.is_dir)
        return self._records_shas(kinds)

    def referenced_shas(self, *, exclude_chat_id: str | None = None, exclude_scope: str | None = None) -> set[str]:
        """Hashes of the assets the records of all chats and scopes name.

        *exclude_chat_id* leaves out that chat, or with *exclude_scope* only its records in that scope.
        """
        kinds: dict[str, str] = {}
        for entry in self._docs.list(SANDBOX, recursive=True):
            key = parse_sandbox_key(entry.key)
            if entry.is_dir or key is None:
                continue
            if key.chat_id == exclude_chat_id and (exclude_scope is None or key.scope == exclude_scope):
                continue
            kinds[entry.key] = key.kind
        return self._records_shas(kinds)

    def delete_chat_state(self, chat_id: str) -> set[str]:
        """Delete the chat's records in this store's scope and return the hashes of the assets they named."""
        shas = self.referenced_chat_shas(chat_id)
        with suppress(StorageNotFoundError):
            self._docs.delete(sandbox_prefix(chat_id, self._scope), recursive=True)
        return shas
