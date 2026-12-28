"""Serves the requesting user's stored assets, such as uploads, library PDFs and extracted images."""

from fastapi import APIRouter, Depends, Request, Response

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity
from backend.routes.deps import get_asset_store
from backend.routes.fileviewer import StoredAsset
from lib.assistant.sandbox_files import PLOTLY_MEDIA_TYPE
from lib.content.attachment_materialize import restore_library_image
from lib.storage.asset_store import Asset, AssetStore
from lib.storage.data_store import InvalidStorageKey, StorageNotFoundError

router = APIRouter(prefix="/api/assets", tags=["assets"])


def _stat_or_restore(assets: AssetStore, logical_path: str, *, host_access: bool) -> Asset:
    """The stored asset, or with *host_access* a MinerU image restored from its Nextcloud copy."""
    asset = assets.stat(logical_path)
    if asset is None and host_access:
        asset = restore_library_image(assets, logical_path)
    if asset is None:
        raise StorageNotFoundError(logical_path)
    return asset


@router.get("/{logical_path:path}")
def get_asset(
    request: Request,
    logical_path: str,
    assets: AssetStore = Depends(get_asset_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> Response:
    with http_errors(((InvalidStorageKey, StorageNotFoundError), 404, "Asset not found")):
        asset = _stat_or_restore(assets, logical_path, host_access=identity.has_host_access)
        response = StoredAsset.of(assets, asset, asset.mime).response(request)
    if response.status_code == 200 and asset.mime == PLOTLY_MEDIA_TYPE:
        # Named by its hash, so it never changes. Only an answer with a weak ETag may be compressed.
        response.headers["ETag"] = f'W/"{asset.sha256}"'
        response.headers["Cache-Control"] = "private, max-age=31536000, immutable"
        del response.headers["Accept-Ranges"]
    return response
