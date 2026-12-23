# `src/lib/os_theme.py`

Turns the user's desktop color scheme file into CSS variables that override the app's built-in colors.

The palette file, deployed by the user's ~/.os dotfiles, is the one color source for Neovim, Pi and this app. The backend's theme route uses this file; without a usable palette the app keeps its built-in fallback colors.

Consumes:
- `~/.config/theme/palette.json`: `dark` and `light` color maps plus `markup` and `syntax` maps from role name to color key

Provides:
- `render_theme_css`: CSS with a dark and a light block of `--md-*` and `--nb-syn-*` variables, or None when the palette is missing, unreadable or malformed

Invariants:
- Variable names match the fallback scheme in `src/frontend/packages/chat-ui/src/scheme.css`
- The selectors' specificity must stay above the fallback's `html:root`, so the override wins in any stylesheet order

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/theme.py`](../backend/routes/theme.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`render_theme_css`](#interface-render_theme_css) | function | ×1 | ×1 | CSS overriding the fallback scheme, or None when there is no usable palette file. | `src/lib/os_theme.py:16-28` |
| [`PALETTE_FILE`](#interface-PALETTE_FILE) | constant | ×0 | ×0 |  | `src/lib/os_theme.py:10` |

<a id="interface-render_theme_css"></a>

**`render_theme_css`** · `src/lib/os_theme.py:16-28` · function · ×1 files · ×1 uses

```python
def render_theme_css(path: Path = PALETTE_FILE) -> str | None
```

CSS overriding the fallback scheme, or None when there is no usable palette file.

<a id="interface-PALETTE_FILE"></a>

**`PALETTE_FILE`** · `src/lib/os_theme.py:10` · constant · ×0 files · ×0 uses

```python
PALETTE_FILE
```
