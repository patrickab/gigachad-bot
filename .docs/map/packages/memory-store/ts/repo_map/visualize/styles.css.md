# `packages/memory-store/ts/repo_map/visualize/styles.css`

The map viewer's base stylesheet: light and dark design tokens, page layout, top bar, start page and messages.

Gives the viewer the look of gigachad-bot's own interface. It covers the tokens and the frame around the regions; what a panel draws inside its region is styled in that panel's own stylesheet, apart from the empty message and the state colour classes, which are shared and styled here.

Consumes:
- State colour variables `--state-<state>-color`, set at runtime by the browser code
- Font rules prepended when the assets are loaded
- Layout classes and `--wiki-width` set by the client's shell

Provides:
- The design tokens that the panel stylesheets and the graph canvas use

Invariants:
- The variables the graph canvas reads must stay plain `oklch()` literals: the canvas cannot resolve `var()` or `color-mix()`
- The ink, paper, surface, shadow, highlight and error colours copy `src/frontend/packages/chat-ui/src/palette.css`, held equal by `explorerPalette.test.ts` there; the light theme's edge and shadow strengths differ on purpose

Facts:
- The page panel's width is limited only here, so the canvas keeps its minimum width unless the window is too narrow for both minimums, where the panel's wins; a drag reads the resulting width back from the layout
- While dragging the splitter, the canvas ignores the pointer, otherwise it would react to the drag and its release
- Panel stylesheets are appended after this file, so they win at equal specificity
- View switching uses `display: none !important` keyed on the body's `data-view`

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)
