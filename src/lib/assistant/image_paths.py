"""Loads the uploaded images a chat request names, for the model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lib.model_access.completions import downscale_img
from lib.storage.asset_store import Asset, AssetStore
from lib.storage.data_store import InvalidStorageKey, StorageNotFoundError, validate_key
from lib.storage.storage_namespace import ATTACHMENT, chat_upload, upload_id

if TYPE_CHECKING:
    from collections.abc import Iterator


_DOWNSCALED_MAX_TOKENS = 2048


def _upload_key(image: str) -> str:
    """*image* as a storage key. Raises InvalidStorageKey when it lies outside the chat uploads."""
    key = validate_key(image)
    if upload_id(key) is None:
        raise InvalidStorageKey(f"Not a chat upload: {key}")
    return key


def _read_upload(assets: AssetStore, key: str) -> Asset:
    """The upload at *key*, also when its project was renamed since."""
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
    seen: set[str] = set()
    for image in images:
        try:
            asset = _read_upload(assets, _upload_key(image)) if "/" in image else assets.read(chat_upload(chat_id, image, slug))
        except (StorageNotFoundError, ValueError):
            continue
        if asset.logical_path not in seen:
            seen.add(asset.logical_path)
            yield asset


def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    images: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]:
    """The uploads *images* name, each once. Missing ones and names of anything but a chat upload are skipped.

    images : list[str]
        with a `/` -> storage key of an upload of any of the user's chats
        bare name -> an upload of this chat, as older clients send it
    """
    return [
        downscale_img(asset.content, max_tokens=_DOWNSCALED_MAX_TOKENS) if downscale else asset.content
        for asset in _chat_uploads(assets, chat_id, slug, images)
        if asset.content is not None
    ]
