# `src/lib/pi_media.py`

Thumbnails of Pi tool-result images, served by `GET /api/pi/media/<sha256>/thumb`.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CACHE_MAX_BYTES`](#interface-CACHE_MAX_BYTES) | constant | ×0 | ×0 |  | `src/lib/pi_media.py:14` |
| [`HASH_PATTERN`](#interface-HASH_PATTERN) | constant | ×0 | ×0 |  | `src/lib/pi_media.py:15` |
| [`THUMB_PX`](#interface-THUMB_PX) | constant | ×0 | ×0 |  | `src/lib/pi_media.py:13` |
| [`forget`](#interface-forget) | function | ×0 | ×0 | Drop the cached thumbnails of *hashes*: pi-host deleted their images with a turn. | `src/lib/pi_media.py:53-58` |
| [`make_thumbnail`](#interface-make_thumbnail) | function | ×0 | ×0 | *data* (PNG, JPEG, GIF or WebP) scaled down to `THUMB_PX` as WebP, smaller images keep their size. ValueError if… | `src/lib/pi_media.py:21-34` |
| [`thumbnail_for`](#interface-thumbnail_for) | function | ×0 | ×0 | The cached thumbnail of *hash_*, or the one made from *load* (stored), None when neither exists. | `src/lib/pi_media.py:37-50` |

<a id="interface-CACHE_MAX_BYTES"></a>

**`CACHE_MAX_BYTES`** · `src/lib/pi_media.py:14` · constant · ×0 files · ×0 uses

```python
CACHE_MAX_BYTES
```

<a id="interface-HASH_PATTERN"></a>

**`HASH_PATTERN`** · `src/lib/pi_media.py:15` · constant · ×0 files · ×0 uses

```python
HASH_PATTERN
```

<a id="interface-THUMB_PX"></a>

**`THUMB_PX`** · `src/lib/pi_media.py:13` · constant · ×0 files · ×0 uses

```python
THUMB_PX
```

<a id="interface-forget"></a>

**`forget`** · `src/lib/pi_media.py:53-58` · function · ×0 files · ×0 uses

```python
def forget(hashes: list[str]) -> None
```

Drop the cached thumbnails of *hashes*: pi-host deleted their images with a turn.

<a id="interface-make_thumbnail"></a>

**`make_thumbnail`** · `src/lib/pi_media.py:21-34` · function · ×0 files · ×0 uses

```python
def make_thumbnail(data: bytes) -> bytes
```

*data* (PNG, JPEG, GIF or WebP) scaled down to `THUMB_PX` as WebP, smaller images keep their size. ValueError if unreadable.

<a id="interface-thumbnail_for"></a>

**`thumbnail_for`** · `src/lib/pi_media.py:37-50` · function · ×0 files · ×0 uses

```python
def thumbnail_for(hash_: str, load: bytes | None = None) -> bytes | None
```

The cached thumbnail of *hash_*, or the one made from *load* (stored), None when neither exists.
