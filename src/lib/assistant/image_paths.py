"""Turn the images a chat request names into payloads for the model and the sandbox agent.

- A name with a `/` is the storage key of an upload of any chat of the user: names like `img-01.png` repeat in every chat,
  and a branched, merged or moved chat shows uploads that lie elsewhere
- A bare name, all that older clients send, is an upload of the open chat
- Missing files, invalid names and keys outside the chat uploads are skipped
- Works with `lib.storage.storage_namespace` (upload keys) and `lib.storage.asset_store`, whose store holds one user's files only
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from agent_sandbox import PromptImage

from lib.model_access.completions import downscale_img
from lib.storage.asset_store import Asset, AssetStore
from lib.storage.data_store import InvalidStorageKey, StorageNotFoundError, validate_key
from lib.storage.storage_namespace import ATTACHMENT, chat_upload, upload_id

if TYPE_CHECKING:
    from collections.abc import Iterator


def _upload_key(image: str) -> str:
    """The storage key *image* spells. Raises InvalidStorageKey when it lies outside the chat uploads."""
    key = validate_key(image)
    if upload_id(key) is None:
        raise InvalidStorageKey(f"Not a chat upload: {key}")
    return key


def _read_upload(assets: AssetStore, key: str) -> Asset:
    """The upload at *key*, found under its project's new slug when a chat open during the rename still names the old one."""
    try:
        return assets.read(key)
    except StorageNotFoundError:
        project_uploads = assets.list(f"{ATTACHMENT}/project", kind="upload")
        renamed = [asset for asset in project_uploads if upload_id(asset.logical_path) == upload_id(key)]
        # A moved chat can hold the same name in two projects: no image is better than the wrong one.
        if len(renamed) != 1:
            raise
        return assets.read(renamed[0].logical_path)


def _chat_uploads(assets: AssetStore, chat_id: str, slug: str | None, images: list[str]) -> Iterator[Asset]:
    """Each upload *images* name, once."""
    seen: set[str] = set()
    for image in images:
        try:
            asset = _read_upload(assets, _upload_key(image)) if "/" in image else assets.read(chat_upload(chat_id, image, slug))
        except (StorageNotFoundError, ValueError):
            continue
        if asset.logical_path not in seen:
            seen.add(asset.logical_path)
            yield asset


def _free_filename(filename: str, taken: set[str]) -> str:
    """*filename*, or the first free `stem (N).suffix` (N from 2) when it is in *taken*."""
    path = PurePosixPath(filename)
    candidate, number = filename, 2
    while candidate in taken:
        candidate = f"{path.stem} ({number}){path.suffix}"
        number += 1
    return candidate


def resolve_sandbox_prompt_images(chat_id: str, slug: str | None, images: list[str], assets: AssetStore) -> tuple[PromptImage, ...]:
    """Read the named image uploads for the workspace agent, which refuses two images of one filename."""
    prompt_images: dict[str, PromptImage] = {}
    for asset in _chat_uploads(assets, chat_id, slug, images):
        if asset.content is None or asset.kind != "upload" or not asset.mime.startswith("image/"):
            continue
        filename = _free_filename(PurePosixPath(asset.logical_path).name, set(prompt_images))
        prompt_images[filename] = PromptImage(filename, asset.content)
    return tuple(prompt_images.values())


def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    images: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]:
    """Load the named uploads, optionally downscaled to 2048 tokens."""
    return [
        downscale_img(asset.content, max_tokens=2048) if downscale else asset.content
        for asset in _chat_uploads(assets, chat_id, slug, images)
        if asset.content is not None
    ]
