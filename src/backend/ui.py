"""The UI at the host's own address: the static export `redeploy.sh` builds into `ui/current` of the state folder.

- Mounted last, so every API route wins; without a build each path answers 404 as before
- Every request looks the folder up anew: a deploy switches the link without a backend restart
- A page still open on a former build loads its later files from that build, while `redeploy.sh` keeps it
- The files hold no data and need no identity, the API they call does
"""

import os
from pathlib import Path
from typing import override

from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from config import state_dir

_IMMUTABLE = "_next/static/"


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
