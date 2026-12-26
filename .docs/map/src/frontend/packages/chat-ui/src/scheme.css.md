# `src/frontend/packages/chat-ui/src/scheme.css`

Default syntax and markdown accent colors, used when the machine supplies no color scheme of its own.

The app shares its code colors with the user's Neovim and Pi terminal. The backend serves the live scheme from the operating system's palette file; this is the copy for installs without one.

Provides:
- `--nb-syn-*` colors for code and `--md-*` colors for prose, in dark and light

Invariants:
- The live stylesheet from `/api/theme.css` (`lib/host_files/os_theme.py`) overrides these values, so both must use the same variable names

Facts:
- Edited by hand, no generator: a changed system scheme does not reach this file
- With a complete, readable `~/.config/theme/palette.json` on the backend's machine, edits here have no visible effect
- Dark is the default; light applies with the `light` class on `<html>`

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)
