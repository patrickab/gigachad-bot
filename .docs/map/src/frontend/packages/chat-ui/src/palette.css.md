# `src/frontend/packages/chat-ui/src/palette.css`

The app's color palette: the values of its role colors, dividers, shadows and overlays for dark and light mode.

The one home of these values for the app; the global stylesheet maps them onto the color names components use, depending on the active theme.

Provides:
- `--gc-dark-*` and `--gc-light-*` variables, both sets always defined

Invariants:
- Components read the mapped names such as `--ink`, never these variables
- Hex and rgb values (notebook paper, chart grid) stand in for oklch where a consumer cannot parse it
- `lib/theme/customTheme.ts` repeats the values it derives custom themes from, so a changed value must be changed there too

Facts:
- Dark surfaces are computed from a lowest level, a highest level and a split between them: change those three, not the single surfaces
- A custom theme overrides these variables on `<html>`
- The phone UI's theme color and the repo-map viewer's stylesheet copy values by hand

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)
