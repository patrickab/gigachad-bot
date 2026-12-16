# `src/lib/sandbox_store.py`

Persist chat-scoped sandbox metadata.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/json_docs.py`](json_docs.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/lib/references.py`](references.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxStore`](#interface-SandboxStore) | class | ×2 | ×5 |  | `src/lib/sandbox_store.py:86-173` |
| [`RunRecord`](#interface-RunRecord) | class | ×1 | ×3 |  | `src/lib/sandbox_store.py:41-47` |
| [`ActivePointer`](#interface-ActivePointer) | class | ×0 | ×0 |  | `src/lib/sandbox_store.py:33-37` |
| [`manifest_asset_shas`](#interface-manifest_asset_shas) | function | ×0 | ×0 | Return Gigachad-owned asset hashes referenced by a native manifest. | `src/lib/sandbox_store.py:68-77` |

<a id="interface-SandboxStore"></a>

**`SandboxStore`** · `src/lib/sandbox_store.py:86-173` · class · ×2 files · ×5 uses

```python
class SandboxStore
```

<a id="interface-RunRecord"></a>

**`RunRecord`** · `src/lib/sandbox_store.py:41-47` · class · ×1 files · ×3 uses

```python
class RunRecord
```

<a id="interface-ActivePointer"></a>

**`ActivePointer`** · `src/lib/sandbox_store.py:33-37` · class · ×0 files · ×0 uses

```python
class ActivePointer
```

<a id="interface-manifest_asset_shas"></a>

**`manifest_asset_shas`** · `src/lib/sandbox_store.py:68-77` · function · ×0 files · ×0 uses

```python
def manifest_asset_shas(manifest: SandboxManifest) -> set[str]
```

Return Gigachad-owned asset hashes referenced by a native manifest.
