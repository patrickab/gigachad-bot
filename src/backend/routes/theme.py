"""Serves the color scheme of the user's desktop as `/api/theme.css`."""

from fastapi import APIRouter, HTTPException, Response

from lib.host_files.os_theme import render_theme_css

router = APIRouter(prefix="/api", tags=["theme"])


@router.get("/theme.css")
def get_theme_css() -> Response:
    """The color scheme of the user's desktop as CSS. 404 without one, and the app keeps its own colors."""
    css = render_theme_css()
    if css is None:
        raise HTTPException(status_code=404, detail="No ~/.config/theme/palette.json")
    return Response(css, media_type="text/css", headers={"Cache-Control": "no-cache"})
