# `src/lib/content/sandbox_store.py`

Stores the JSON records of a chat's sandbox: its runs, workspace manifests and which manifest is current.

A manifest describes one saved sandbox workspace and its outputs. The bytes themselves live in the asset store; these records also answer which of those assets are still needed.

Consumes:
- The user's data store, under the sandbox namespace
- The manifest format of the agent_sandbox package

Provides:
- A checkpoint that writes manifest, current pointer and run records in one transaction
- The asset hashes a chat references in the store's scope, or those of all chats and scopes except one chat or one scope of it

Invariants:
- Manifests may name only this app's content-addressed assets, and the workspace asset must match the workspace hash
- A manifest's ID must match the key it is stored under

State:
- Documents under sandbox/<chat>/<scope>: active.json, runs and manifests

Facts:
- A checkpoint given a latest run but no manifest drops that run's record: pass no latest run in that case
- A manifest that fails validation counts as referencing nothing, so its assets can be collected as unused
- Deleting a chat's records leaves the assets; the caller gets their hashes to clean up

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/json_docs.py`](../storage/json_docs.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/lib/assistant/sandbox_service.py`](../assistant/sandbox_service.py.md)
- [`src/lib/content/references.py`](references.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxStore`](#interface-SandboxStore) | class | ×2 | ×6 |  | `src/lib/content/sandbox_store.py:86-173` |
| [`RunRecord`](#interface-RunRecord) | class | ×1 | ×3 |  | `src/lib/content/sandbox_store.py:41-47` |
| [`ActivePointer`](#interface-ActivePointer) | class | ×0 | ×0 |  | `src/lib/content/sandbox_store.py:33-37` |
| [`manifest_asset_shas`](#interface-manifest_asset_shas) | function | ×0 | ×0 | Return Gigachad-owned asset hashes referenced by a native manifest. | `src/lib/content/sandbox_store.py:68-77` |

<a id="interface-SandboxStore"></a>

**`SandboxStore`** · `src/lib/content/sandbox_store.py:86-173` · class · ×2 files · ×6 uses

```python
class SandboxStore
```

<a id="interface-RunRecord"></a>

**`RunRecord`** · `src/lib/content/sandbox_store.py:41-47` · class · ×1 files · ×3 uses

```python
class RunRecord
```

<a id="interface-ActivePointer"></a>

**`ActivePointer`** · `src/lib/content/sandbox_store.py:33-37` · class · ×0 files · ×0 uses

```python
class ActivePointer
```

<a id="interface-manifest_asset_shas"></a>

**`manifest_asset_shas`** · `src/lib/content/sandbox_store.py:68-77` · function · ×0 files · ×0 uses

```python
def manifest_asset_shas(manifest: SandboxManifest) -> set[str]
```

Return Gigachad-owned asset hashes referenced by a native manifest.
