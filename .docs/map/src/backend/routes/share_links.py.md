# `src/backend/routes/share_links.py`

Share links over HTTP (`lib.share_links`).

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/canvases.py`](canvases.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/canvas_store.py`](../../lib/canvas_store.py.md)
- [`src/lib/changes.py`](../../lib/changes.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/postgres_pool.py`](../../lib/postgres_pool.py.md)
- [`src/lib/share_links.py`](../../lib/share_links.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareTargetRequest`](#interface-ShareTargetRequest) | class | ×0 | ×0 |  | `src/backend/routes/share_links.py:50-52` |
| [`create_share`](#interface-create_share) | function | ×0 | ×0 | Issue the resource's link secret, replacing any previous one. The secret is never shown again. | `src/backend/routes/share_links.py:67-71` |
| [`describe_shared`](#interface-describe_shared) | function | ×0 | ×0 | What the link opens and how. The owner's full key stays private, only its name is shown. | `src/backend/routes/share_links.py:98-101` |
| [`get_canvas_grant`](#interface-get_canvas_grant) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:86-89` |
| [`get_grant`](#interface-get_grant) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:79-83` |
| [`guest_router`](#interface-guest_router) | constant | ×0 | ×0 |  | `src/backend/routes/share_links.py:35` |
| [`owner_router`](#interface-owner_router) | constant | ×0 | ×0 |  | `src/backend/routes/share_links.py:34` |
| [`read_share`](#interface-read_share) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:61-63` |
| [`read_shared_canvas`](#interface-read_shared_canvas) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:115-116` |
| [`read_shared_content`](#interface-read_shared_content) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:105-111` |
| [`revoke_share`](#interface-revoke_share) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:75-76` |
| [`stream_shared_canvas`](#interface-stream_shared_canvas) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:127-131` |
| [`submit_shared_mutations`](#interface-submit_shared_mutations) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:120-123` |

<a id="interface-ShareTargetRequest"></a>

**`ShareTargetRequest`** · `src/backend/routes/share_links.py:50-52` · class · ×0 files · ×0 uses

```python
class ShareTargetRequest(BaseModel)
```

<a id="interface-create_share"></a>

**`create_share`** · `src/backend/routes/share_links.py:67-71` · function · ×0 files · ×0 uses

```python
def create_share(request: ShareTargetRequest, links: ShareLinks = Depends(get_share_links)) -> dict[str, str]
```

Issue the resource's link secret, replacing any previous one. The secret is never shown again.

<a id="interface-describe_shared"></a>

**`describe_shared`** · `src/backend/routes/share_links.py:98-101` · function · ×0 files · ×0 uses

```python
def describe_shared(grant: ShareGrant = Depends(get_grant)) -> dict[str, Any]
```

What the link opens and how. The owner's full key stays private, only its name is shown.

<a id="interface-get_canvas_grant"></a>

**`get_canvas_grant`** · `src/backend/routes/share_links.py:86-89` · function · ×0 files · ×0 uses

```python
def get_canvas_grant(grant: ShareGrant = Depends(get_grant)) -> ShareGrant
```

<a id="interface-get_grant"></a>

**`get_grant`** · `src/backend/routes/share_links.py:79-83` · function · ×0 files · ×0 uses

```python
def get_grant(secret: str) -> ShareGrant
```

<a id="interface-guest_router"></a>

**`guest_router`** · `src/backend/routes/share_links.py:35` · constant · ×0 files · ×0 uses

```python
guest_router
```

<a id="interface-owner_router"></a>

**`owner_router`** · `src/backend/routes/share_links.py:34` · constant · ×0 files · ×0 uses

```python
owner_router
```

<a id="interface-read_share"></a>

**`read_share`** · `src/backend/routes/share_links.py:61-63` · function · ×0 files · ×0 uses

```python
def read_share(kind: Kind, key: str, links: ShareLinks = Depends(get_share_links)) -> dict[str, Access | None]
```

<a id="interface-read_shared_canvas"></a>

**`read_shared_canvas`** · `src/backend/routes/share_links.py:115-116` · function · ×0 files · ×0 uses

```python
async def read_shared_canvas(grant: ShareGrant = Depends(get_canvas_grant)) -> dict[str, Any]
```

<a id="interface-read_shared_content"></a>

**`read_shared_content`** · `src/backend/routes/share_links.py:105-111` · function · ×0 files · ×0 uses

```python
def read_shared_content(grant: ShareGrant = Depends(get_grant)) -> Response
```

<a id="interface-revoke_share"></a>

**`revoke_share`** · `src/backend/routes/share_links.py:75-76` · function · ×0 files · ×0 uses

```python
def revoke_share(kind: Kind, key: str, links: ShareLinks = Depends(get_share_links)) -> None
```

<a id="interface-stream_shared_canvas"></a>

**`stream_shared_canvas`** · `src/backend/routes/share_links.py:127-131` · function · ×0 files · ×0 uses

```python
async def stream_shared_canvas(
    secret: str, sinceRevision: int = Query(default=0, ge=0), grant: ShareGrant = Depends(get_canvas_grant),
) -> EventSourceResponse
```

<a id="interface-submit_shared_mutations"></a>

**`submit_shared_mutations`** · `src/backend/routes/share_links.py:120-123` · function · ×0 files · ×0 uses

```python
async def submit_shared_mutations(
    request: CanvasMutationBatchRequest, grant: ShareGrant = Depends(get_canvas_grant),
) -> dict[str, int]
```
