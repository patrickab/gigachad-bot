# `src/backend/routes/share_links.py`

HTTP routes for share links: owners create and revoke them, guests open the one shared file or canvas without a login.

Owners manage the link of a resource under `/api/shares`. Anyone holding a link's secret reaches that single resource under `/api/shared/{secret}`, where reads and canvas edits run in the owner's storage.

Consumes:
- The share-link store, which resolves a secret to its owner and target and announces a link's creation, replacement and revocation as a change
- The canvas routes' snapshot, mutation, follow and stream helpers, so shared and owned canvases behave the same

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
- A guest's canvas stream checks the secret on every update of the follow feed, also the empty one that a link change causes, so revoking ends an idle stream
- Guest writes carry no device id on purpose, so they reach every device of the owner, the sharing one included

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/canvases.py`](canvases.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/content/canvas_store.py`](../../lib/content/canvas_store.py.md)
- [`src/lib/content/share_links.py`](../../lib/content/share_links.py.md)
- [`src/lib/storage/changes.py`](../../lib/storage/changes.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareAccessState`](#interface-ShareAccessState) | class | ×0 | ×0 | `access` is None while the resource has no link. | `src/backend/routes/share_links.py:47-50` |
| [`ShareLink`](#interface-ShareLink) | class | ×0 | ×0 |  | `src/backend/routes/share_links.py:53-55` |
| [`ShareTargetRequest`](#interface-ShareTargetRequest) | class | ×0 | ×0 |  | `src/backend/routes/share_links.py:42-44` |
| [`SharedResource`](#interface-SharedResource) | class | ×0 | ×0 |  | `src/backend/routes/share_links.py:58-60` |
| [`create_share`](#interface-create_share) | function | ×0 | ×0 | Issue the resource's link secret, replacing any previous one. The secret is never shown again. | `src/backend/routes/share_links.py:75-79` |
| [`describe_shared`](#interface-describe_shared) | function | ×0 | ×0 | What the link opens and how. | `src/backend/routes/share_links.py:106-110` |
| [`get_canvas_grant`](#interface-get_canvas_grant) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:94-97` |
| [`get_grant`](#interface-get_grant) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:87-91` |
| [`guest_router`](#interface-guest_router) | constant | ×0 | ×0 |  | `src/backend/routes/share_links.py:35` |
| [`owner_router`](#interface-owner_router) | constant | ×0 | ×0 |  | `src/backend/routes/share_links.py:34` |
| [`read_share`](#interface-read_share) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:69-71` |
| [`read_shared_canvas`](#interface-read_shared_canvas) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:124-125` |
| [`read_shared_content`](#interface-read_shared_content) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:114-120` |
| [`revoke_share`](#interface-revoke_share) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:83-84` |
| [`stream_shared_canvas`](#interface-stream_shared_canvas) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:136-140` |
| [`submit_shared_mutations`](#interface-submit_shared_mutations) | function | ×0 | ×0 |  | `src/backend/routes/share_links.py:129-132` |

<a id="interface-ShareAccessState"></a>

**`ShareAccessState`** · `src/backend/routes/share_links.py:47-50` · class · ×0 files · ×0 uses

```python
class ShareAccessState(BaseModel)
```

`access` is None while the resource has no link.

<a id="interface-ShareLink"></a>

**`ShareLink`** · `src/backend/routes/share_links.py:53-55` · class · ×0 files · ×0 uses

```python
class ShareLink(BaseModel)
```

<a id="interface-ShareTargetRequest"></a>

**`ShareTargetRequest`** · `src/backend/routes/share_links.py:42-44` · class · ×0 files · ×0 uses

```python
class ShareTargetRequest(BaseModel)
```

<a id="interface-SharedResource"></a>

**`SharedResource`** · `src/backend/routes/share_links.py:58-60` · class · ×0 files · ×0 uses

```python
class SharedResource(BaseModel)
```

<a id="interface-create_share"></a>

**`create_share`** · `src/backend/routes/share_links.py:75-79` · function · ×0 files · ×0 uses

```python
def create_share(request: ShareTargetRequest, links: ShareLinks = Depends(get_share_links)) -> dict[str, str]
```

Issue the resource's link secret, replacing any previous one. The secret is never shown again.

<a id="interface-describe_shared"></a>

**`describe_shared`** · `src/backend/routes/share_links.py:106-110` · function · ×0 files · ×0 uses

```python
def describe_shared(grant: ShareGrant = Depends(get_grant)) -> dict[str, Any]
```

What the link opens and how.

<a id="interface-get_canvas_grant"></a>

**`get_canvas_grant`** · `src/backend/routes/share_links.py:94-97` · function · ×0 files · ×0 uses

```python
def get_canvas_grant(grant: ShareGrant = Depends(get_grant)) -> ShareGrant
```

<a id="interface-get_grant"></a>

**`get_grant`** · `src/backend/routes/share_links.py:87-91` · function · ×0 files · ×0 uses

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

**`read_share`** · `src/backend/routes/share_links.py:69-71` · function · ×0 files · ×0 uses

```python
def read_share(kind: Kind, key: str, links: ShareLinks = Depends(get_share_links)) -> dict[str, Access | None]
```

<a id="interface-read_shared_canvas"></a>

**`read_shared_canvas`** · `src/backend/routes/share_links.py:124-125` · function · ×0 files · ×0 uses

```python
async def read_shared_canvas(grant: ShareGrant = Depends(get_canvas_grant), *, packed: bool = False) -> dict[str, Any]
```

<a id="interface-read_shared_content"></a>

**`read_shared_content`** · `src/backend/routes/share_links.py:114-120` · function · ×0 files · ×0 uses

```python
def read_shared_content(grant: ShareGrant = Depends(get_grant)) -> Response
```

<a id="interface-revoke_share"></a>

**`revoke_share`** · `src/backend/routes/share_links.py:83-84` · function · ×0 files · ×0 uses

```python
def revoke_share(kind: Kind, key: str, links: ShareLinks = Depends(get_share_links)) -> None
```

<a id="interface-stream_shared_canvas"></a>

**`stream_shared_canvas`** · `src/backend/routes/share_links.py:136-140` · function · ×0 files · ×0 uses

```python
async def stream_shared_canvas(
    secret: str, sinceRevision: int = Query(default=0, ge=0), grant: ShareGrant = Depends(get_canvas_grant),
) -> EventSourceResponse
```

<a id="interface-submit_shared_mutations"></a>

**`submit_shared_mutations`** · `src/backend/routes/share_links.py:129-132` · function · ×0 files · ×0 uses

```python
async def submit_shared_mutations(
    request: CanvasMutationBatchRequest, grant: ShareGrant = Depends(get_canvas_grant),
) -> dict[str, int]
```
