# `src/lib/assistant/image_paths.py`

Loads the images a user uploaded to a chat so they can be sent along with a prompt.

A chat request names the images the model should see. This turns those names into image content, either for a direct model call or for the agent in the sandboxed workspace. Branched, merged and moved chats show uploads of other chats, so an image is named by its storage key; a bare file name, as older clients send it, means the open chat's own upload.

Consumes:
- The asset store of one user, where uploads lie under the chat they were uploaded in

Provides:
- Image bytes for model calls, optionally scaled down to 2048 tokens
- Images for the sandbox agent under distinct filenames
- A key outside the chat uploads is never read

Invariants:
- The sandbox library refuses two images of one filename, so a repeated name such as `img-01.png` gets a number

Facts:
- Missing files and invalid names are skipped silently, so the result can be shorter than the list of names
- An upload named twice is loaded once
- A project key that is not stored is looked up by chat id and file name under the other projects, as a chat open during a project rename still names the old slug; when several uploads fit, none is taken
- Only the sandbox variant checks that an asset is an uploaded image; the model variant takes every named upload with content

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/model_access/completions.py`](../model_access/completions.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolve_chat_image_paths`](#interface-resolve_chat_image_paths) | function | ×1 | ×1 | Load the named uploads, optionally downscaled to 2048 tokens. | `src/lib/assistant/image_paths.py:81-93` |
| [`resolve_sandbox_prompt_images`](#interface-resolve_sandbox_prompt_images) | function | ×1 | ×1 | Read the named image uploads for the workspace agent, which refuses two images of one filename. | `src/lib/assistant/image_paths.py:70-78` |

<a id="interface-resolve_chat_image_paths"></a>

**`resolve_chat_image_paths`** · `src/lib/assistant/image_paths.py:81-93` · function · ×1 files · ×1 uses

```python
def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    images: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]
```

Load the named uploads, optionally downscaled to 2048 tokens.

<a id="interface-resolve_sandbox_prompt_images"></a>

**`resolve_sandbox_prompt_images`** · `src/lib/assistant/image_paths.py:70-78` · function · ×1 files · ×1 uses

```python
def resolve_sandbox_prompt_images(chat_id: str, slug: str | None, images: list[str], assets: AssetStore) -> tuple[PromptImage, ...]
```

Read the named image uploads for the workspace agent, which refuses two images of one filename.
