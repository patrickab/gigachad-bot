# `src/backend/routes/theme.py`

?

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/lib/os_theme.py`](../../lib/os_theme.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_theme_css`](#interface-get_theme_css) | function | ×0 | ×0 | The user's ~/.os color scheme; 404 without it, so the stylesheet link is a no-op and the bundled fallback stays. | `src/backend/routes/theme.py:9-14` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/theme.py:5` |

<a id="interface-get_theme_css"></a>

**`get_theme_css`** · `src/backend/routes/theme.py:9-14` · function · ×0 files · ×0 uses

```python
def get_theme_css() -> Response
```

The user's ~/.os color scheme; 404 without it, so the stylesheet link is a no-op and the bundled fallback stays.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/theme.py:5` · constant · ×0 files · ×0 uses

```python
router
```
