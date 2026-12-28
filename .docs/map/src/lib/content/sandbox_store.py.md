# `src/lib/content/sandbox_store.py`

Reads and deletes the records older chats have of sandbox runs, to know which stored files they use.

Nothing writes these records any more; they go with their chat.

Consumes:
- The user's data store under the sandbox namespace
- The manifest format of the agent_sandbox package

Provides:
- The asset hashes records reference, and deletion of a chat's records, answering the hashes to clean up

Invariants:
- Manifests may name only this app's content-addressed assets

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/json_docs.py`](../storage/json_docs.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/lib/assistant/sandbox_files.py`](../assistant/sandbox_files.py.md)
- [`src/lib/content/references.py`](references.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxStore`](#interface-SandboxStore) | class | ×2 | ×3 |  | `src/lib/content/sandbox_store.py:59-105` |
| [`manifest_asset_shas`](#interface-manifest_asset_shas) | function | ×0 | ×0 | The hashes of all assets *manifest* names. Raises `ValueError` when one is not stored by this app. | `src/lib/content/sandbox_store.py:41-50` |

<a id="interface-SandboxStore"></a>

**`SandboxStore`** · `src/lib/content/sandbox_store.py:59-105` · class · ×2 files · ×3 uses

```python
class SandboxStore
```

<a id="interface-manifest_asset_shas"></a>

**`manifest_asset_shas`** · `src/lib/content/sandbox_store.py:41-50` · function · ×0 files · ×0 uses

```python
def manifest_asset_shas(manifest: SandboxManifest) -> set[str]
```

The hashes of all assets *manifest* names. Raises `ValueError` when one is not stored by this app.
