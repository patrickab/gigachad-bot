"""The UI at the host's own address: the static export `redeploy.sh` builds into `ui/current` of the state folder.

- Mounted last, so every API route wins; without a build each path answers 404 as before
- Every request looks the folder up anew: a deploy switches the link without a backend restart
- A page still open on a former build loads its later files from that build, while `redeploy.sh` keeps it
- The compressed copies `scripts/compress_ui.py` left beside a file are sent instead of it to browsers that accept them
- The files hold no data and need no identity, the API they call does
"""

import mimetypes
import os
from pathlib import Path
from typing import override

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, Response
from starlette.staticfiles import NotModifiedResponse, StaticFiles
from starlette.types import Scope

from backend.http_plumbing import accepted_encoding
from config import state_dir

_IMMUTABLE = "_next/static/"
_COPIES = {"br": ".br", "gzip": ".gz"}


class UiFiles(StaticFiles):
    def __init__(self) -> None:
        super().__init__(directory=state_dir() / "ui" / "current", html=True, check_dir=False)

    @override
    async def check_config(self) -> None:
        """A host may have no build yet: the paths are then not found, instead of an error."""

    @override
    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        found = super().lookup_path(path)
        if found[1] is not None or not path.startswith(_IMMUTABLE):
            return found
        for build in sorted((state_dir() / "ui").glob("[0-9]*"), reverse=True):
            former = StaticFiles(directory=build, check_dir=False).lookup_path(path)
            if former[1] is not None:
                return former
        return found

    @override
    def file_response(
        self, full_path: str | os.PathLike[str], stat_result: os.stat_result, scope: Scope, status_code: int = 200
    ) -> Response:
        request_headers = Headers(scope=scope)
        copies = {name: copy for name, suffix in _COPIES.items() if (copy := Path(f"{full_path}{suffix}")).is_file()}
        if not copies:
            return super().file_response(full_path, stat_result, scope, status_code)
        headers = {"Vary": "Accept-Encoding"}
        # A range counts the bytes of the file itself.
        encoding = None if "range" in request_headers else accepted_encoding(request_headers, copies)
        if encoding is not None:
            headers["Content-Encoding"] = encoding
        response = FileResponse(
            full_path if encoding is None else copies[encoding],
            status_code=status_code,
            headers=headers,
            media_type=mimetypes.guess_type(full_path)[0],
            stat_result=stat_result if encoding is None else copies[encoding].stat(),
        )
        return NotModifiedResponse(response.headers) if self.is_not_modified(response.headers, request_headers) else response

    @override
    async def get_response(self, path: str, scope: Scope) -> Response:
        if path.startswith("api/"):
            # A caller of the API reads errors as JSON, never the UI's own 404 page.
            raise HTTPException(status_code=404)
        # The export writes the page `/share` as `share.html`.
        has_page = not Path(path).suffix and self.lookup_path(f"{path}.html")[1] is not None
        response = await super().get_response(f"{path}.html" if has_page else path, scope)
        # The other names stay the same across builds. A missing file may exist again after the next deploy.
        is_immutable = path.startswith(_IMMUTABLE) and response.status_code in (200, 304)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if is_immutable else "no-cache"
        return response
