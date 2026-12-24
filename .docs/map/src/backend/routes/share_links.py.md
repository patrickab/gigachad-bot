# `src/backend/routes/share_links.py`

HTTP routes for share links: owners create and revoke them, guests open the one shared file or canvas without a login.

Owners manage the link of a resource under `/api/shares`. Anyone holding a link's secret reaches that single resource under `/api/shared/{secret}`, where reads and canvas edits run in the owner's storage.

Consumes:
- The share-link store, which resolves a secret to its owner and target
- The canvas routes' snapshot, mutation and stream helpers, so shared and owned canvases behave the same

Provides:
- Login-free access to exactly one resource per secret, live canvas editing included
- An owner can see whether a resource is shared, but the secret is answered only once, at creation

Invariants:
- An unknown, rotated or revoked secret gets the same 404 on every guest route
- Guests see only the resource's name, never the owner's full key
- Shared bytes (`/content`) are never cached (`no-store`) and a canvas snapshot is revalidated on each use, so a new request fails at once after revoking
- Shared bytes are sent with `nosniff` and a sandbox policy, since they render on the API origin and must not run script there

Facts:
- PDFs are exempt from the sandbox policy: browsers refuse to show them in a sandboxed document
- Creating a link again replaces the previous secret
- Revoking publishes no change: an idle canvas stream ends only at the canvas's next change, before delivering it
- Guest writes carry no device id on purpose, so they reach every device of the owner, the sharing one included

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/canvases.py`](canvases.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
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
| [`ShareAccessState`](#interface-ShareAccessState) | class | ×0 | ×0 | `access` is None while the resource has no link. | `src/backend/routes/share_links.py:56-59` |
| [`ShareLink`](#interface-ShareLink) | class | ×0 | ×0 |  | `src/backend/routes/share_links.py:62-64` |
| [`ShareTargetRequest`](#interface-ShareTargetRequest) | class | ×0 | ×0 |  | `src/backend/routes/share_links.py:51-53` |
| [`SharedResource`](#interface-SharedResource) | class | ×0 | ×0 |  | `src/backend/routes/share_links.py:67-69` |
| [`create_share`](#interface-create_share) | function | ×0 | ×0 | Issue the resource's link secret, replacing any previous one. The secret is never shown again. | `src/backend/routes/share_links.py:84-88` |
| [`describe_shared`](#interface-describe_shared) | function | ×0 | ×0 | What the link opens and how. The owner's full key stays private, only its name is shown. | `src/backend/routes/share_links.py:115-118` |
| [`get_canvas_grant`](#interface-get_canvas_grant) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:103-106` |
| [`get_grant`](#interface-get_grant) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:96-100` |
| [`guest_router`](#interface-guest_router) | constant | ×0 | ×0 |  | `src/backend/routes/share_links.py:36` |
| [`owner_router`](#interface-owner_router) | constant | ×0 | ×0 |  | `src/backend/routes/share_links.py:35` |
| [`read_share`](#interface-read_share) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:78-80` |
| [`read_shared_canvas`](#interface-read_shared_canvas) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:132-133` |
| [`read_shared_content`](#interface-read_shared_content) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:122-128` |
| [`revoke_share`](#interface-revoke_share) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:92-93` |
| [`stream_shared_canvas`](#interface-stream_shared_canvas) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:144-148` |
| [`submit_shared_mutations`](#interface-submit_shared_mutations) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:137-140` |

<a id="interface-ShareAccessState"></a>

**`ShareAccessState`** · `src/backend/routes/share_links.py:56-59` · class · ×0 files · ×0 uses

```python
class ShareAccessState(BaseModel)
```

`access` is None while the resource has no link.

<a id="interface-ShareLink"></a>

**`ShareLink`** · `src/backend/routes/share_links.py:62-64` · class · ×0 files · ×0 uses

```python
class ShareLink(BaseModel)
```

<a id="interface-ShareTargetRequest"></a>

**`ShareTargetRequest`** · `src/backend/routes/share_links.py:51-53` · class · ×0 files · ×0 uses

```python
class ShareTargetRequest(BaseModel)
```

<a id="interface-SharedResource"></a>

**`SharedResource`** · `src/backend/routes/share_links.py:67-69` · class · ×0 files · ×0 uses

```python
class SharedResource(BaseModel)
```

<a id="interface-create_share"></a>

**`create_share`** · `src/backend/routes/share_links.py:84-88` · function · ×0 files · ×0 uses

```python
def create_share(request: ShareTargetRequest, links: ShareLinks = Depends(get_share_links)) -> dict[str, str]
```

Issue the resource's link secret, replacing any previous one. The secret is never shown again.

<a id="interface-describe_shared"></a>

**`describe_shared`** · `src/backend/routes/share_links.py:115-118` · function · ×0 files · ×0 uses

```python
def describe_shared(grant: ShareGrant = Depends(get_grant)) -> dict[str, Any]
```

What the link opens and how. The owner's full key stays private, only its name is shown.

<a id="interface-get_canvas_grant"></a>

**`get_canvas_grant`** · `src/backend/routes/share_links.py:103-106` · function · ×0 files · ×0 uses

```python
def get_canvas_grant(grant: ShareGrant = Depends(get_grant)) -> ShareGrant
```

<a id="interface-get_grant"></a>

**`get_grant`** · `src/backend/routes/share_links.py:96-100` · function · ×0 files · ×0 uses

```python
def get_grant(secret: str) -> ShareGrant
```

<a id="interface-guest_router"></a>

**`guest_router`** · `src/backend/routes/share_links.py:36` · constant · ×0 files · ×0 uses

```python
guest_router
```

<a id="interface-owner_router"></a>

**`owner_router`** · `src/backend/routes/share_links.py:35` · constant · ×0 files · ×0 uses

```python
owner_router
```

<a id="interface-read_share"></a>

**`read_share`** · `src/backend/routes/share_links.py:78-80` · function · ×0 files · ×0 uses

```python
def read_share(kind: Kind, key: str, links: ShareLinks = Depends(get_share_links)) -> dict[str, Access | None]
```

<a id="interface-read_shared_canvas"></a>

**`read_shared_canvas`** · `src/backend/routes/share_links.py:132-133` · function · ×0 files · ×0 uses

```python
async def read_shared_canvas(grant: ShareGrant = Depends(get_canvas_grant)) -> dict[str, Any]
```

<a id="interface-read_shared_content"></a>

**`read_shared_content`** · `src/backend/routes/share_links.py:122-128` · function · ×0 files · ×0 uses

```python
def read_shared_content(grant: ShareGrant = Depends(get_grant)) -> Response
```

<a id="interface-revoke_share"></a>

**`revoke_share`** · `src/backend/routes/share_links.py:92-93` · function · ×0 files · ×0 uses

```python
def revoke_share(kind: Kind, key: str, links: ShareLinks = Depends(get_share_links)) -> None
```

<a id="interface-stream_shared_canvas"></a>

**`stream_shared_canvas`** · `src/backend/routes/share_links.py:144-148` · function · ×0 files · ×0 uses

```python
async def stream_shared_canvas(
    secret: str, sinceRevision: int = Query(default=0, ge=0), grant: ShareGrant = Depends(get_canvas_grant),
) -> EventSourceResponse
```

<a id="interface-submit_shared_mutations"></a>

**`submit_shared_mutations`** · `src/backend/routes/share_links.py:137-140` · function · ×0 files · ×0 uses

```python
async def submit_shared_mutations(
    request: CanvasMutationBatchRequest, grant: ShareGrant = Depends(get_canvas_grant),
) -> dict[str, int]
```
