# `src/lib/content/share_links.py`

Creates, revokes and resolves public share links, secrets that grant one stored document or asset of their owner.

The owner creates a link for a document or asset; a visitor's secret resolves to a grant that acts with the owner's authority. Canvases are shared for editing, everything else for viewing.

Consumes:
- The `share_links` table and the document and asset stores, read as the owner

Provides:
- At most one link per resource: creating again replaces the secret and ends the old one at once
- The secret is returned once; the database holds its SHA-256 hash
- `find_grant` answers None for an unknown, replaced or revoked secret, and needs no user scope
- Creating and revoking announce `share_link` on the change channel
- A missing resource raises `ShareTargetNotFound`

Invariants:
- The column names of the resource kinds go into SQL unescaped, so they must never come from user input
- `find_grant` relies on the table setting exactly one target column per row

Facts:
- The header says a link follows its resource through renames and ends with it; this file does nothing on a rename or delete
- An unsalted hash suffices because the secret has 256 random bits

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/canvas_store.py`](canvas_store.py.md)
- [`src/lib/foundation/mime.py`](../foundation/mime.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/changes.py`](../storage/changes.py.md)
- [`src/lib/storage/postgres_data_store.py`](../storage/postgres_data_store.py.md)

## Imported by

- [`src/backend/routes/canvases.py`](../../backend/routes/canvases.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/share_links.py`](../../backend/routes/share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareLinks`](#interface-ShareLinks) | class | ×2 | ×5 | The owner's side: create, inspect and revoke the links of their own resources. | `src/lib/content/share_links.py:94-131` |
| [`Access`](#interface-Access) | constant | ×1 | ×3 |  | `src/lib/content/share_links.py:29` |
| [`Kind`](#interface-Kind) | constant | ×1 | ×4 |  | `src/lib/content/share_links.py:28` |
| [`SHARE_LINK`](#interface-SHARE_LINK) | constant | ×1 | ×1 |  | `src/lib/content/share_links.py:33` |
| [`ShareGrant`](#interface-ShareGrant) | class | ×1 | ×10 | What a live secret grants: its owner's resource, acted on with the owner's authority. | `src/lib/content/share_links.py:82-86` |
| [`ShareTarget`](#interface-ShareTarget) | class | ×1 | ×2 | One shareable resource of a user: a document key or an asset path. | `src/lib/content/share_links.py:62-78` |
| [`ShareTargetNotFound`](#interface-ShareTargetNotFound) | class | ×1 | ×1 | The owner has no such resource to share. | `src/lib/content/share_links.py:36-37` |
| [`View`](#interface-View) | constant | ×1 | ×1 |  | `src/lib/content/share_links.py:30` |
| [`find_grant`](#interface-find_grant) | function | ×1 | ×2 | What a live secret grants, None for an unknown, rotated or revoked one. | `src/lib/content/share_links.py:134-147` |

<a id="interface-ShareLinks"></a>

**`ShareLinks`** · `src/lib/content/share_links.py:94-131` · class · ×2 files · ×5 uses

```python
class ShareLinks
```

The owner's side: create, inspect and revoke the links of their own resources.

<a id="interface-Access"></a>

**`Access`** · `src/lib/content/share_links.py:29` · constant · ×1 files · ×3 uses

```python
Access
```

<a id="interface-Kind"></a>

**`Kind`** · `src/lib/content/share_links.py:28` · constant · ×1 files · ×4 uses

```python
Kind
```

<a id="interface-SHARE_LINK"></a>

**`SHARE_LINK`** · `src/lib/content/share_links.py:33` · constant · ×1 files · ×1 uses

```python
SHARE_LINK
```

<a id="interface-ShareGrant"></a>

**`ShareGrant`** · `src/lib/content/share_links.py:82-86` · class · ×1 files · ×10 uses

```python
class ShareGrant
```

What a live secret grants: its owner's resource, acted on with the owner's authority.

<a id="interface-ShareTarget"></a>

**`ShareTarget`** · `src/lib/content/share_links.py:62-78` · class · ×1 files · ×2 uses

```python
class ShareTarget
```

One shareable resource of a user: a document key or an asset path.

<a id="interface-ShareTargetNotFound"></a>

**`ShareTargetNotFound`** · `src/lib/content/share_links.py:36-37` · class · ×1 files · ×1 uses

```python
class ShareTargetNotFound(LookupError)
```

The owner has no such resource to share.

<a id="interface-View"></a>

**`View`** · `src/lib/content/share_links.py:30` · constant · ×1 files · ×1 uses

```python
View
```

<a id="interface-find_grant"></a>

**`find_grant`** · `src/lib/content/share_links.py:134-147` · function · ×1 files · ×2 uses

```python
def find_grant(pool: ConnectionPool, secret: str) -> ShareGrant | None
```

What a live secret grants, None for an unknown, rotated or revoked one.
