# `src/backend/routes/memory.py`

The memory window's REST surface: list, read and change the login's memory-store root through `memory_store.store`.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/memory_context.py`](../../lib/memory_context.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentEntry`](#interface-DocumentEntry) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:52-55` |
| [`Fact`](#interface-Fact) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:65-69` |
| [`MemoryApplyRequest`](#interface-MemoryApplyRequest) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:37-39` |
| [`MemoryApplyResult`](#interface-MemoryApplyResult) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:110-111` |
| [`MemoryDocument`](#interface-MemoryDocument) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:78-80` |
| [`MemoryEntry`](#interface-MemoryEntry) | class | ×0 | ×0 | A memory in a listing; `error` is set only for a file the store could not read. | `src/backend/routes/memory.py:42-49` |
| [`MemoryFacts`](#interface-MemoryFacts) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:72-75` |
| [`MemoryListing`](#interface-MemoryListing) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:58-62` |
| [`MemoryOpFailure`](#interface-MemoryOpFailure) | class | ×0 | ×0 | `op` and `path` echo the request's values as sent, so a malformed op still gets its failure. | `src/backend/routes/memory.py:96-103` |
| [`MemoryOpResult`](#interface-MemoryOpResult) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:106-107` |
| [`MemoryOpSuccess`](#interface-MemoryOpSuccess) | class | ×0 | ×0 | `id` is set only for add and update: the new fact's id. | `src/backend/routes/memory.py:87-93` |
| [`MemoryRead`](#interface-MemoryRead) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:83-84` |
| [`MemoryRootDep`](#interface-MemoryRootDep) | constant | ×0 | ×0 |  | `src/backend/routes/memory.py:34` |
| [`apply_memory_ops`](#interface-apply_memory_ops) | function | ×0 | ×0 |  | `src/backend/routes/memory.py:151-153` |
| [`get_memory_root`](#interface-get_memory_root) | function | ×0 | ×0 |  | `src/backend/routes/memory.py:30-31` |
| [`list_memories`](#interface-list_memories) | function | ×0 | ×0 |  | `src/backend/routes/memory.py:135-137` |
| [`read_memory`](#interface-read_memory) | function | ×0 | ×0 |  | `src/backend/routes/memory.py:141-147` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/memory.py:24` |

<a id="interface-DocumentEntry"></a>

**`DocumentEntry`** · `src/backend/routes/memory.py:52-55` · class · ×0 files · ×0 uses

```python
class DocumentEntry(BaseModel)
```

<a id="interface-Fact"></a>

**`Fact`** · `src/backend/routes/memory.py:65-69` · class · ×0 files · ×0 uses

```python
class Fact(BaseModel)
```

<a id="interface-MemoryApplyRequest"></a>

**`MemoryApplyRequest`** · `src/backend/routes/memory.py:37-39` · class · ×0 files · ×0 uses

```python
class MemoryApplyRequest(BaseModel)
```

<a id="interface-MemoryApplyResult"></a>

**`MemoryApplyResult`** · `src/backend/routes/memory.py:110-111` · class · ×0 files · ×0 uses

```python
class MemoryApplyResult(BaseModel)
```

<a id="interface-MemoryDocument"></a>

**`MemoryDocument`** · `src/backend/routes/memory.py:78-80` · class · ×0 files · ×0 uses

```python
class MemoryDocument(BaseModel)
```

<a id="interface-MemoryEntry"></a>

**`MemoryEntry`** · `src/backend/routes/memory.py:42-49` · class · ×0 files · ×0 uses

```python
class MemoryEntry(BaseModel)
```

A memory in a listing; `error` is set only for a file the store could not read.

<a id="interface-MemoryFacts"></a>

**`MemoryFacts`** · `src/backend/routes/memory.py:72-75` · class · ×0 files · ×0 uses

```python
class MemoryFacts(BaseModel)
```

<a id="interface-MemoryListing"></a>

**`MemoryListing`** · `src/backend/routes/memory.py:58-62` · class · ×0 files · ×0 uses

```python
class MemoryListing(BaseModel)
```

<a id="interface-MemoryOpFailure"></a>

**`MemoryOpFailure`** · `src/backend/routes/memory.py:96-103` · class · ×0 files · ×0 uses

```python
class MemoryOpFailure(BaseModel)
```

`op` and `path` echo the request's values as sent, so a malformed op still gets its failure.

<a id="interface-MemoryOpResult"></a>

**`MemoryOpResult`** · `src/backend/routes/memory.py:106-107` · class · ×0 files · ×0 uses

```python
class MemoryOpResult(RootModel[MemoryOpSuccess | MemoryOpFailure])
```

<a id="interface-MemoryOpSuccess"></a>

**`MemoryOpSuccess`** · `src/backend/routes/memory.py:87-93` · class · ×0 files · ×0 uses

```python
class MemoryOpSuccess(BaseModel)
```

`id` is set only for add and update: the new fact's id.

<a id="interface-MemoryRead"></a>

**`MemoryRead`** · `src/backend/routes/memory.py:83-84` · class · ×0 files · ×0 uses

```python
class MemoryRead(RootModel[Annotated[MemoryFacts | MemoryDocument, Field(discriminator="kind")]])
```

<a id="interface-MemoryRootDep"></a>

**`MemoryRootDep`** · `src/backend/routes/memory.py:34` · constant · ×0 files · ×0 uses

```python
MemoryRootDep
```

<a id="interface-apply_memory_ops"></a>

**`apply_memory_ops`** · `src/backend/routes/memory.py:151-153` · function · ×0 files · ×0 uses

```python
def apply_memory_ops(req: MemoryApplyRequest, root: MemoryRootDep) -> dict
```

<a id="interface-get_memory_root"></a>

**`get_memory_root`** · `src/backend/routes/memory.py:30-31` · function · ×0 files · ×0 uses

```python
def get_memory_root(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Path
```

<a id="interface-list_memories"></a>

**`list_memories`** · `src/backend/routes/memory.py:135-137` · function · ×0 files · ×0 uses

```python
def list_memories(root: MemoryRootDep, memory_store: str = "", path: str = "") -> dict
```

<a id="interface-read_memory"></a>

**`read_memory`** · `src/backend/routes/memory.py:141-147` · function · ×0 files · ×0 uses

```python
def read_memory(root: MemoryRootDep, memory_store: str, path: str) -> dict
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/memory.py:24` · constant · ×0 files · ×0 uses

```python
router
```
