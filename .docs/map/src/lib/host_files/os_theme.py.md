# `src/lib/host_files/os_theme.py`

Turns the user's system-wide colour palette file into CSS that overrides the app's built-in colours

When the file is missing or unusable, the app keeps the fallback colours shipped with the chat UI package.

Consumes:
- `~/.config/theme/palette.json`: colour tables `dark` and `light`, and `markup` and `syntax` tables mapping a role to a colour key

Provides:
- CSS variables for both themes, or None when there is no usable palette

Invariants:
- Variable names (`--md-*`, `--nb-syn-*`) must match the fallback in `src/frontend/packages/chat-ui/src/scheme.css`

Facts:
- All or nothing: one role naming a missing colour key silently discards the whole palette
- The doubled `:root:root` selector is deliberate: it beats the fallback's `html:root` whatever the stylesheet order

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imported by

- [`src/backend/routes/theme.py`](../../backend/routes/theme.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`render_theme_css`](#interface-render_theme_css) | function | ×1 | ×1 | CSS that overrides the app's own color variables, None when there is no usable palette file. | `src/lib/host_files/os_theme.py:12-24` |
| [`PALETTE_FILE`](#interface-PALETTE_FILE) | constant | ×0 | ×0 |  | `src/lib/host_files/os_theme.py:6` |

<a id="interface-render_theme_css"></a>

**`render_theme_css`** · `src/lib/host_files/os_theme.py:12-24` · function · ×1 files · ×1 uses

```python
def render_theme_css(path: Path = PALETTE_FILE) -> str | None
```

CSS that overrides the app's own color variables, None when there is no usable palette file.

<a id="interface-PALETTE_FILE"></a>

**`PALETTE_FILE`** · `src/lib/host_files/os_theme.py:6` · constant · ×0 files · ×0 uses

```python
PALETTE_FILE
```
