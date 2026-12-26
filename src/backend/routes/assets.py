"""Authenticated byte serving for stored assets, always scoped to the requesting user's store.

``fileviewer.StoredAsset`` answers revalidations and byte ranges without reading the whole content, and sandboxes
everything but PDFs through ``http_plumbing.content_policy``.
"""

from fastapi import APIRouter, Depends, Request, Response

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity
from backend.routes.deps import get_asset_store
from backend.routes.fileviewer import StoredAsset
from lib.assistant.sandbox_service import PLOTLY_MEDIA_TYPE
from lib.content.attachment_materialize import restore_library_image
from lib.storage.asset_store import Asset, AssetStore
from lib.storage.data_store import InvalidStorageKey, StorageNotFoundError

router = APIRouter(prefix="/api/assets", tags=["assets"])


def _stat_or_restore(assets: AssetStore, logical_path: str, *, host_access: bool) -> Asset:
    """The stored asset, else a MinerU image restored from the host's Nextcloud copy, for host-access logins only."""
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
    # The store is scoped to this user, so another user's asset is absent here.
    # Answer 404 so it stays undiscoverable.
    with http_errors(((InvalidStorageKey, StorageNotFoundError), 404, "Asset not found")):
        asset = _stat_or_restore(assets, logical_path, host_access=identity.has_host_access)
        response = StoredAsset.of(assets, asset, asset.mime).response(request)
    if response.status_code == 200 and asset.mime == PLOTLY_MEDIA_TYPE:
        # Named by its hash, so it never changes. The weak ETag lets `TransferMiddleware` compress it.
        response.headers["ETag"] = f'W/"{asset.sha256}"'
        response.headers["Cache-Control"] = "private, max-age=31536000, immutable"
        del response.headers["Accept-Ranges"]
    return response
