# `src/backend/routes/theme.py`

Serves the host's desktop color scheme as a stylesheet, so the web app matches the user's system theme.

Consumes:
- The color palette on the host at `~/.config/theme/palette.json`

Provides:
- `/api/theme.css`, revalidated by the browser on each use (`no-cache`)

Facts:
- The 404 without a palette is intended: the stylesheet link then does nothing and the app's bundled colors stay

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/lib/host_files/os_theme.py`](../../lib/host_files/os_theme.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_theme_css`](#interface-get_theme_css) | function | ×0 | ×0 | The user's ~/.os color scheme; 404 without it, so the stylesheet link is a no-op and the bundled fallback stays. | `src/backend/routes/theme.py:15-20` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/theme.py:11` |

<a id="interface-get_theme_css"></a>

**`get_theme_css`** · `src/backend/routes/theme.py:15-20` · function · ×0 files · ×0 uses

```python
def get_theme_css() -> Response
```

The user's ~/.os color scheme; 404 without it, so the stylesheet link is a no-op and the bundled fallback stays.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/theme.py:11` · constant · ×0 files · ×0 uses

```python
router
```
