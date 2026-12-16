# `src/lib/image_paths.py`

Resolve chat upload filenames into image payloads.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolve_chat_image_paths`](#interface-resolve_chat_image_paths) | function | ×1 | ×1 | Load chat upload images, optionally downscaled to 2048 tokens. Missing files are skipped. | `src/lib/image_paths.py:38-50` |
| [`resolve_sandbox_prompt_images`](#interface-resolve_sandbox_prompt_images) | function | ×1 | ×1 | Read only this user's chat uploads for the workspace agent. | `src/lib/image_paths.py:29-35` |

<a id="interface-resolve_chat_image_paths"></a>

**`resolve_chat_image_paths`** · `src/lib/image_paths.py:38-50` · function · ×1 files · ×1 uses

```python
def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    filenames: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]
```

Load chat upload images, optionally downscaled to 2048 tokens. Missing files are skipped.

<a id="interface-resolve_sandbox_prompt_images"></a>

**`resolve_sandbox_prompt_images`** · `src/lib/image_paths.py:29-35` · function · ×1 files · ×1 uses

```python
def resolve_sandbox_prompt_images(chat_id: str, slug: str | None, filenames: list[str], assets: AssetStore) -> tuple[PromptImage, ...]
```

Read only this user's chat uploads for the workspace agent.
