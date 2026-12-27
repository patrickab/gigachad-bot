# UI

Clean, calm UI that lets the user focus on the content (chat, document, canvas).

## Style

- **Content first**: the work surface gets the space. Chrome stays small and quiet.
- **Minimal**: no decoration without a function. Remove an element before adding one.
- **Low noise**: muted colors, no heavy borders, no badges or animation for their own sake.
- **Progressive disclosure**: secondary controls appear on hover or focus, and common actions stay one click away.
- **Consistent**: new controls copy the shape, size, colors and states of their neighbors.
- **Stable**: adding a control must not shift or resize existing ones.
- **Shared primitives**: reuse the components in `src/frontend/components/ui/` before writing custom markup. Extend a primitive if it falls short, rather than forking a one-off.
- **Floating surfaces**: `FloatingWindow` and `Dialog` fill with `bg-card`, like sidebars and turn cards, never `bg-paper` (the app's background). Blocks inside them are `bg-surface` insets; menus are `bg-surface`.
- **Sidebars**: every sidebar is a `SidePanel` with a `SidePanelScroll` for its scrolling content. No hand-rolled `<aside>` panels.
  - One surface; sections are parted by the thin line (`SIDEBAR_LINE_CLASS`), which also cuts scrolling content. No fades.
  - What the right sidebar can open is a tab in its row, there before it is opened (`PanelLauncher`).
  - A view with a navigation of its own (the diff's changed files) takes over the left sidebar while it shows (`components/ui/SidebarTakeover.tsx`), instead of a second list beside it. An arrow leads back to the app's navigation, and the user's open or shut sidebar returns with it.
- **Accessible**: icon-only buttons have an `aria-label`. Keyboard focus is always visible.

## Hints

- Prefer intuitive, minimal UI over explanatory hints for every input or keybinding. Do not add routine helper text or instructional placeholders.
- Use consistent keybindings: Enter confirms, Esc cancels or closes, Shift+Enter inserts a newline in multiline inputs. The composer's markdown draft is the exception: Enter and Shift+Enter insert a newline, Ctrl+Enter sends. A block opened in rendered markdown is another: Enter continues the list or adds a line, Ctrl+Enter or leaving it saves; where the file is saved while typing, Esc closes it and keeps the text.
- Keep accessible labels and meaningful errors, they are not instructional hints.
- No hover tooltips, except on rendered markdown and the composer's send button (it names the send keys).
- While the backend is unreachable, the composer refuses sends and new uploads and says so in a status line above the draft. One failing live stream does not block it. The sidebar foot and the mobile header show the state of the live streams.

## Custom theme

- The user can replace the palette (settings, "Theme"): every color a component paints comes from a role token, or it stays behind when the theme changes
- Code that reads colors itself (canvas, plots, diagrams, terminals) redraws on `usePaletteKey` as well as `useThemeName`
- The accent belongs to links, focus, selected text and the send button only. Red, yellow and blue mean danger, warning and work under way in every theme
- `src/frontend/lib/theme/customTheme.ts` derives the colors and keeps text readable on every level. It repeats values of `palette.css`: change both, a test compares them
