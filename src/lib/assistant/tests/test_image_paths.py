"""Which stored images a chat request's `img_paths` reach, for the model and for the sandbox agent."""

from agent_sandbox import PromptImage

from lib.assistant.image_paths import resolve_chat_image_paths, resolve_sandbox_prompt_images
from tests.support.database import clean_database_fixture, database_url_fixture, make_asset_store, postgres_pool_fixture  # noqa: F401
from tests.support.stores import MemoryAssetStore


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


PARENT_IMAGE = "attachment/chat/parent/img-01.png"
BRANCH_IMAGE = "attachment/project/proj/chat/branch/img-01.png"


def _assets_of_parent_and_branch() -> MemoryAssetStore:
    assets = MemoryAssetStore()
    assets.write("upload", PARENT_IMAGE, b"parent", mime="image/png")
    assets.write("upload", BRANCH_IMAGE, b"branch", mime="image/png")
    return assets


def _model_images(assets: MemoryAssetStore, *images: str) -> list[bytes | str]:
    return resolve_chat_image_paths("parent", None, list(images), downscale=False, assets=assets)


def test_images_of_one_name_from_two_chats_resolve_to_their_own_bytes() -> None:
    assets = _assets_of_parent_and_branch()

    assert _model_images(assets, BRANCH_IMAGE, PARENT_IMAGE) == [b"branch", b"parent"]


def test_a_bare_name_is_an_upload_of_the_open_chat() -> None:
    assets = _assets_of_parent_and_branch()

    assert _model_images(assets, "img-01.png") == [b"parent"]
    assert resolve_chat_image_paths("branch", "proj", ["img-01.png"], downscale=False, assets=assets) == [b"branch"]


def test_a_key_outside_the_chat_uploads_is_not_read() -> None:
    assets = _assets_of_parent_and_branch()
    traversal = "attachment/chat/parent/../../../PDFs/paper.pdf"
    outside = ["project/proj/document/plot.png", "PDFs/paper.pdf", "sandbox/assets/abc", traversal]
    for key in outside:
        assets.write("upload", key, b"private", mime="image/png")

    assert _model_images(assets, *outside) == []
    assert assets.read_keys == []


def test_an_image_named_by_the_old_slug_of_a_renamed_project_is_found() -> None:
    assets = _assets_of_parent_and_branch()
    old_key = "attachment/project/old-slug/chat/branch/img-01.png"

    assert _model_images(assets, old_key) == [b"branch"]


def test_an_old_slug_that_fits_two_uploads_names_neither() -> None:
    assets = _assets_of_parent_and_branch()
    assets.write("upload", "attachment/project/other/chat/branch/img-01.png", b"after a move")

    assert _model_images(assets, "attachment/project/old-slug/chat/branch/img-01.png") == []


def test_the_sandbox_gets_images_of_one_name_under_distinct_filenames() -> None:
    assets = _assets_of_parent_and_branch()

    resolved = resolve_sandbox_prompt_images("parent", None, [PARENT_IMAGE, BRANCH_IMAGE, "img-01.png"], assets)

    assert [(image.filename, image.content) for image in resolved] == [("img-01.png", b"parent"), ("img-01 (2).png", b"branch")]
