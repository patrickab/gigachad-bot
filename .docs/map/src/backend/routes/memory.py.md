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
| [`MemoryApplyRequest`](#interface-MemoryApplyRequest) | class | ×0 | ×0 |  | `src/backend/routes/memory.py:33-35` |
| [`MemoryRootDep`](#interface-MemoryRootDep) | constant | ×0 | ×0 |  | `src/backend/routes/memory.py:30` |
| [`apply_memory_ops`](#interface-apply_memory_ops) | function | ×0 | ×0 |  | `src/backend/routes/memory.py:75-77` |
| [`get_memory_root`](#interface-get_memory_root) | function | ×0 | ×0 |  | `src/backend/routes/memory.py:26-27` |
| [`list_memories`](#interface-list_memories) | function | ×0 | ×0 |  | `src/backend/routes/memory.py:59-61` |
| [`read_memory`](#interface-read_memory) | function | ×0 | ×0 |  | `src/backend/routes/memory.py:65-71` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/memory.py:20` |

<a id="interface-MemoryApplyRequest"></a>

**`MemoryApplyRequest`** · `src/backend/routes/memory.py:33-35` · class · ×0 files · ×0 uses

```python
class MemoryApplyRequest(BaseModel)
```

<a id="interface-MemoryRootDep"></a>

**`MemoryRootDep`** · `src/backend/routes/memory.py:30` · constant · ×0 files · ×0 uses

```python
MemoryRootDep
```

<a id="interface-apply_memory_ops"></a>

**`apply_memory_ops`** · `src/backend/routes/memory.py:75-77` · function · ×0 files · ×0 uses

```python
def apply_memory_ops(req: MemoryApplyRequest, root: MemoryRootDep) -> dict
```

<a id="interface-get_memory_root"></a>

**`get_memory_root`** · `src/backend/routes/memory.py:26-27` · function · ×0 files · ×0 uses

```python
def get_memory_root(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Path
```

<a id="interface-list_memories"></a>

**`list_memories`** · `src/backend/routes/memory.py:59-61` · function · ×0 files · ×0 uses

```python
def list_memories(root: MemoryRootDep, memory_store: str = "", path: str = "") -> dict
```

<a id="interface-read_memory"></a>

**`read_memory`** · `src/backend/routes/memory.py:65-71` · function · ×0 files · ×0 uses

```python
def read_memory(root: MemoryRootDep, memory_store: str, path: str) -> dict
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/memory.py:20` · constant · ×0 files · ×0 uses

```python
router
```
