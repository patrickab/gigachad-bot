from agent_sandbox import PromptImage

from lib.image_paths import resolve_chat_image_paths, resolve_sandbox_prompt_images
from tests.conftest import make_asset_store
from tests.fakes import MemoryAssetStore


def _assets_with_upload(mime: str | None = None) -> MemoryAssetStore:
    assets = MemoryAssetStore()
    assets.write("upload", "attachment/chat/chat-123/diagram.png", b"image-bytes", mime=mime)
    return assets


def test_resolve_sandbox_images_forwards_only_owned_image_uploads() -> None:
    assets = _assets_with_upload("image/png")

    resolved = resolve_sandbox_prompt_images("chat-123", None, ["diagram.png", "../host-path.png"], assets)

    assert isinstance(resolved[0], PromptImage)
    assert [(image.filename, image.content) for image in resolved] == [("diagram.png", b"image-bytes")]
    assert assets.read_keys == ["attachment/chat/chat-123/diagram.png"]


def test_the_model_gets_only_the_users_own_uploads_of_the_chat(postgres_pool, clean_database) -> None:
    alice_assets, _ = make_asset_store(postgres_pool, "alice@example.test")
    bob_assets, _ = make_asset_store(postgres_pool, "bob@example.test")
    alice_assets.write("upload", "attachment/chat/chat-1/mine.png", b"mine")
    alice_assets.write("upload", "attachment/chat/chat-2/other-chat.png", b"other chat")
    bob_assets.write("upload", "attachment/chat/chat-1/theirs.png", b"theirs")
    bob_assets.write("upload", "attachment/chat/chat-1/mine.png", b"their file of the same name")
    filenames = ["missing.png", "theirs.png", "other-chat.png", "../chat-2/other-chat.png", "", "mine.png"]

    images = resolve_chat_image_paths("chat-1", None, filenames, downscale=False, assets=alice_assets)

    assert images == [b"mine"]
