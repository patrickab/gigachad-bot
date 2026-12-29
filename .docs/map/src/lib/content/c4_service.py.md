# `src/lib/content/c4_service.py`

Client of the local diagram service that parses, lays out and edits architecture diagram sources (LikeC4).

Consumes:
- The service in `src/c4` over HTTP (`POST /model`, `POST /apply`), by default at the `development`/`c4` address; the client reads `C4_SERVICE_URL` for another one

Provides:
- Rendering sources and saved layouts to a laid-out model, and applying a batch of editing operations
- HTTP 422 surfaces as `ArchitectureError`; an unreachable service or any other failed status as `C4ServiceUnavailable`
- Both answers hold the complete set of layouts, and `apply_operations` also all sources, not only what changed

Facts:
- The read timeout is 60 s because the service parses again after each operation of a batch
- Model fields other than parse errors pass through to the browser unchecked, so the client does not need to know them
- Parse error lines are zero-based

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/architecture_workspace.py`](architecture_workspace.py.md)
- [`src/lib/foundation/addresses.py`](../foundation/addresses.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/routes/architecture.py`](../../backend/routes/architecture.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/content/architecture_service.py`](architecture_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ApplyResult`](#interface-ApplyResult) | class | ×1 | ×1 |  | `src/lib/content/c4_service.py:48-51` |
| [`C4Error`](#interface-C4Error) | class | ×1 | ×1 | A LikeC4 parse error, *line* zero-based. | `src/lib/content/c4_service.py:27-32` |
| [`C4Model`](#interface-C4Model) | class | ×1 | ×2 | The model as the UI draws it; all but its parse errors passes through to the browser as is. | `src/lib/content/c4_service.py:35-40` |
| [`C4ServiceUnavailable`](#interface-C4ServiceUnavailable) | class | ×1 | ×1 | The C4 service is not running or failed internally. | `src/lib/content/c4_service.py:23-24` |
| [`RenderResult`](#interface-RenderResult) | class | ×0 | ×0 |  | `src/lib/content/c4_service.py:43-45` |
| [`apply_operations`](#interface-apply_operations) | function | ×0 | ×0 | Apply *ops* in order, new top-level elements into the source file *home*. | `src/lib/content/c4_service.py:70-77` |
| [`render`](#interface-render) | function | ×0 | ×0 | The laid-out model with the saved layouts in *snapshots* applied, and every layout the workspace should now hold. | `src/lib/content/c4_service.py:65-67` |

<a id="interface-ApplyResult"></a>

**`ApplyResult`** · `src/lib/content/c4_service.py:48-51` · class · ×1 files · ×1 uses

```python
class ApplyResult(RenderResult)
```

<a id="interface-C4Error"></a>

**`C4Error`** · `src/lib/content/c4_service.py:27-32` · class · ×1 files · ×1 uses

```python
class C4Error(BaseModel)
```

A LikeC4 parse error, *line* zero-based.

<a id="interface-C4Model"></a>

**`C4Model`** · `src/lib/content/c4_service.py:35-40` · class · ×1 files · ×2 uses

```python
class C4Model(BaseModel)
```

The model as the UI draws it; all but its parse errors passes through to the browser as is.

<a id="interface-C4ServiceUnavailable"></a>

**`C4ServiceUnavailable`** · `src/lib/content/c4_service.py:23-24` · class · ×1 files · ×1 uses

```python
class C4ServiceUnavailable(RuntimeError)
```

The C4 service is not running or failed internally.

<a id="interface-RenderResult"></a>

**`RenderResult`** · `src/lib/content/c4_service.py:43-45` · class · ×0 files · ×0 uses

```python
class RenderResult(BaseModel)
```

<a id="interface-apply_operations"></a>

**`apply_operations`** · `src/lib/content/c4_service.py:70-77` · function · ×0 files · ×0 uses

```python
async def apply_operations(
    sources: dict[str, str], snapshots: dict[str, str], ops: list[dict[str, Any]], home: str | None,
) -> ApplyResult
```

Apply *ops* in order, new top-level elements into the source file *home*.

The result holds all sources and all saved layouts the workspace should have now, not only the changed ones.

<a id="interface-render"></a>

**`render`** · `src/lib/content/c4_service.py:65-67` · function · ×0 files · ×0 uses

```python
async def render(sources: dict[str, str], snapshots: dict[str, str]) -> RenderResult
```

The laid-out model with the saved layouts in *snapshots* applied, and every layout the workspace should now hold.
