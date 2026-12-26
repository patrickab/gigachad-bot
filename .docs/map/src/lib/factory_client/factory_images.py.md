# `src/lib/factory_client/factory_images.py`

Stores images attached to a factory task or message where the coding agent can open them.

The agent factory accepts text only, so an attached image is saved on the host and the frontend adds its absolute path to the text. The coding agent then opens it by that path with its read tool.

Consumes:
- The uploaded file's name, content type and bytes

Provides:
- The stored image's absolute path
- A check that accepts only png, jpg, gif and webp

Invariants:
- The stored name holds only word characters, dots and dashes, so neither a path nor an @ mention splits on it
- Images stay outside every repository, so none gets committed

State:
- Files under ~/.cache/gigachad/factory-images; nothing here deletes them

Facts:
- The 20 MB limit is only defined here; the store function does not enforce it
- The type is taken from the file name first and from the content type only when the name has no suffix; the bytes are not inspected

## Directory

- [`src/lib/factory_client/`](../factory_client.md)

## Imported by

- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`IMAGES_DIRECTORY`](#interface-IMAGES_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_images.py:11` |
| [`IMAGE_SUFFIXES`](#interface-IMAGE_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_images.py:13` |
| [`MAX_IMAGE_BYTES`](#interface-MAX_IMAGE_BYTES) | constant | ×0 | ×0 |  | `src/lib/factory_client/factory_images.py:12` |
| [`image_suffix`](#interface-image_suffix) | function | ×0 | ×0 | The image suffix of *filename*, else of *content_type*; ValueError for anything but png, jpg, gif and webp. | `src/lib/factory_client/factory_images.py:17-23` |
| [`store_image`](#interface-store_image) | function | ×0 | ×0 | Write *content* to `&lt;YYYYMMDD-HHMMSS>-&lt;id>-&lt;name>&lt;suffix>` in *directory* (default `IMAGES_DIRECTORY`), return its… | `src/lib/factory_client/factory_images.py:26-34` |

<a id="interface-IMAGES_DIRECTORY"></a>

**`IMAGES_DIRECTORY`** · `src/lib/factory_client/factory_images.py:11` · constant · ×0 files · ×0 uses

```python
IMAGES_DIRECTORY
```

<a id="interface-IMAGE_SUFFIXES"></a>

**`IMAGE_SUFFIXES`** · `src/lib/factory_client/factory_images.py:13` · constant · ×0 files · ×0 uses

```python
IMAGE_SUFFIXES
```

<a id="interface-MAX_IMAGE_BYTES"></a>

**`MAX_IMAGE_BYTES`** · `src/lib/factory_client/factory_images.py:12` · constant · ×0 files · ×0 uses

```python
MAX_IMAGE_BYTES
```

<a id="interface-image_suffix"></a>

**`image_suffix`** · `src/lib/factory_client/factory_images.py:17-23` · function · ×0 files · ×0 uses

```python
def image_suffix(filename: str, content_type: str | None) -> str
```

The image suffix of *filename*, else of *content_type*; ValueError for anything but png, jpg, gif and webp.

<a id="interface-store_image"></a>

**`store_image`** · `src/lib/factory_client/factory_images.py:26-34` · function · ×0 files · ×0 uses

```python
def store_image(filename: str, suffix: str, content: bytes, now: datetime, directory: Path | None = None) -> Path
```

Write *content* to `<YYYYMMDD-HHMMSS>-<id>-<name><suffix>` in *directory* (default `IMAGES_DIRECTORY`), return its path.
The client's name loses its folders and anything a path or an `@` mention splits on.
