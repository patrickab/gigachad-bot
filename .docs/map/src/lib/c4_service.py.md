# `src/lib/c4_service.py`

Client for the loopback LikeC4 service in ``src/c4`` (parsing, layout, surgical edits).

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/architecture_workspace.py`](architecture_workspace.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/architecture.py`](../backend/routes/architecture.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/architecture_service.py`](architecture_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ApplyResult`](#interface-ApplyResult) | class | ×2 | ×2 |  | `src/lib/c4_service.py:44-47` |
| [`C4Error`](#interface-C4Error) | class | ×1 | ×1 | A LikeC4 parse error, *line* zero-based. | `src/lib/c4_service.py:23-28` |
| [`C4Model`](#interface-C4Model) | class | ×1 | ×1 | The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is. | `src/lib/c4_service.py:31-36` |
| [`C4ServiceUnavailable`](#interface-C4ServiceUnavailable) | class | ×1 | ×1 | The C4 service is not running or failed internally. | `src/lib/c4_service.py:19-20` |
| [`RenderResult`](#interface-RenderResult) | class | ×0 | ×0 |  | `src/lib/c4_service.py:39-41` |
| [`apply_operations`](#interface-apply_operations) | function | ×0 | ×0 | Apply *ops* in order, new top-level elements into *home*. | `src/lib/c4_service.py:66-73` |
| [`render`](#interface-render) | function | ×0 | ×0 | The parsed, laid-out model with saved positions applied, plus the snapshots its pinned views now have. | `src/lib/c4_service.py:61-63` |

<a id="interface-ApplyResult"></a>

**`ApplyResult`** · `src/lib/c4_service.py:44-47` · class · ×2 files · ×2 uses

```python
class ApplyResult(RenderResult)
```

<a id="interface-C4Error"></a>

**`C4Error`** · `src/lib/c4_service.py:23-28` · class · ×1 files · ×1 uses

```python
class C4Error(BaseModel)
```

A LikeC4 parse error, *line* zero-based.

<a id="interface-C4Model"></a>

**`C4Model`** · `src/lib/c4_service.py:31-36` · class · ×1 files · ×1 uses

```python
class C4Model(BaseModel)
```

The model as the UI draws it; only its parse errors are read here, the rest passes through to the browser as is.

<a id="interface-C4ServiceUnavailable"></a>

**`C4ServiceUnavailable`** · `src/lib/c4_service.py:19-20` · class · ×1 files · ×1 uses

```python
class C4ServiceUnavailable(RuntimeError)
```

The C4 service is not running or failed internally.

<a id="interface-RenderResult"></a>

**`RenderResult`** · `src/lib/c4_service.py:39-41` · class · ×0 files · ×0 uses

```python
class RenderResult(BaseModel)
```

<a id="interface-apply_operations"></a>

**`apply_operations`** · `src/lib/c4_service.py:66-73` · function · ×0 files · ×0 uses

```python
async def apply_operations(
    sources: dict[str, str], snapshots: dict[str, str], ops: list[dict[str, Any]], home: str | None,
) -> ApplyResult
```

Apply *ops* in order, new top-level elements into *home*.

Returns the edited sources, every snapshot file the workspace should hold, the model, and what each operation created.

<a id="interface-render"></a>

**`render`** · `src/lib/c4_service.py:61-63` · function · ×0 files · ×0 uses

```python
async def render(sources: dict[str, str], snapshots: dict[str, str]) -> RenderResult
```

The parsed, laid-out model with saved positions applied, plus the snapshots its pinned views now have.
