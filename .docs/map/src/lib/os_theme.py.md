# `src/lib/os_theme.py`

The user's oh-lucy-evening scheme from `~/.config/theme/palette.json` (deployed by the ~/.os dotfiles), as CSS…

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
