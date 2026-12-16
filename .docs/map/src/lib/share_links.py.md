# `src/lib/share_links.py`

Share links: a revocable secret granting one stored resource of its owner to whoever holds it.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/canvas_store.py`](canvas_store.py.md)
- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/mime.py`](mime.py.md)
- [`src/lib/postgres_data_store.py`](postgres_data_store.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/share_links.py`](../backend/routes/share_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShareLinks`](#interface-ShareLinks) | class | ×2 | ×5 | The owner's side: create, inspect and revoke the links of their own resources. | `src/lib/share_links.py:96-131` |
| [`Access`](#interface-Access) | constant | ×1 | ×1 |  | `src/lib/share_links.py:34` |
| [`Kind`](#interface-Kind) | constant | ×1 | ×4 |  | `src/lib/share_links.py:33` |
| [`ShareGrant`](#interface-ShareGrant) | class | ×1 | ×10 | What a live secret grants: its owner's resource, acted on with the owner's authority. | `src/lib/share_links.py:84-88` |
| [`ShareTarget`](#interface-ShareTarget) | class | ×1 | ×2 | One shareable resource of a user: a document key or an asset path. | `src/lib/share_links.py:64-80` |
| [`ShareTargetNotFound`](#interface-ShareTargetNotFound) | class | ×1 | ×1 | The owner has no such resource to share. | `src/lib/share_links.py:38-39` |
| [`find_grant`](#interface-find_grant) | function | ×1 | ×2 | What a live secret grants, None for an unknown, rotated or revoked one. | `src/lib/share_links.py:134-147` |
| [`View`](#interface-View) | constant | ×0 | ×0 |  | `src/lib/share_links.py:35` |

<a id="interface-ShareLinks"></a>

**`ShareLinks`** · `src/lib/share_links.py:96-131` · class · ×2 files · ×5 uses

```python
class ShareLinks
```

The owner's side: create, inspect and revoke the links of their own resources.

<a id="interface-Access"></a>

**`Access`** · `src/lib/share_links.py:34` · constant · ×1 files · ×1 uses

```python
Access
```

<a id="interface-Kind"></a>

**`Kind`** · `src/lib/share_links.py:33` · constant · ×1 files · ×4 uses

```python
Kind
```

<a id="interface-ShareGrant"></a>

**`ShareGrant`** · `src/lib/share_links.py:84-88` · class · ×1 files · ×10 uses

```python
class ShareGrant
```

What a live secret grants: its owner's resource, acted on with the owner's authority.

<a id="interface-ShareTarget"></a>

**`ShareTarget`** · `src/lib/share_links.py:64-80` · class · ×1 files · ×2 uses

```python
class ShareTarget
```

One shareable resource of a user: a document key or an asset path.

<a id="interface-ShareTargetNotFound"></a>

**`ShareTargetNotFound`** · `src/lib/share_links.py:38-39` · class · ×1 files · ×1 uses

```python
class ShareTargetNotFound(LookupError)
```

The owner has no such resource to share.

<a id="interface-find_grant"></a>

**`find_grant`** · `src/lib/share_links.py:134-147` · function · ×1 files · ×2 uses

```python
def find_grant(pool: ConnectionPool, secret: str) -> ShareGrant | None
```

What a live secret grants, None for an unknown, rotated or revoked one.

<a id="interface-View"></a>

**`View`** · `src/lib/share_links.py:35` · constant · ×0 files · ×0 uses

```python
View
```
