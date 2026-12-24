# `src/lib/image_paths.py`

Loads the images a user uploaded to a chat so they can be sent along with a prompt.

A chat message names its uploads by file name only. This turns those names into image content, either for a direct model call or for the agent in the sandboxed workspace.

Consumes:
- The asset store of one user, where uploads lie under their chat

Provides:
- Image bytes for model calls, optionally scaled down to 2048 tokens
- Named images for the sandbox agent

Facts:
- Missing files and invalid names are skipped silently, so the result can be shorter than the list of names
- Only the sandbox variant checks that an asset is an uploaded image; the model variant takes every named upload with content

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
