# UI

Clean, calm UI that lets the user focus on the content (chat, document, canvas).

## Style

- **Content first**: the work surface gets the space. Chrome stays small and quiet.
- **Minimal**: no decoration without a function. Remove an element before adding one.
- **Low noise**: muted colors, no heavy borders, no badges or animation for their own sake.
- **Session states**: every list and step shows a session by `SessionDot`, one of five looks. `features/threads/threadSessions.ts` owns which state is which.
  - Needs you: exclamation mark in the color of the text beside it, so grey in a list and brighter in the selected row, never red (question, failed run, failed merge). Working: blue pulsing dot. Merging: yellow pulsing dot (also a review). Done: green check. Pending: still grey ring.
  - The finer state is only in the tooltip and accessible name. Unread is the weight of the title, never a dot of its own. Only what works right now moves.
  - The factory's tree, pages and graph draw plans and tasks with the same looks (`planGraph/StateDot.tsx`) and add two quiet signs: a minus for blocked, a cross for cancelled.
  - A new state joins one of the five; a sixth look needs something the user would do differently.
- **Notifications** interrupt only for a session that needs the user or finished work he waits for; the rules live in `features/threads/notificationRules.ts`.
- **Progressive disclosure**: secondary controls appear on hover or focus, and common actions stay one click away.
  - A control revealed on hover is hidden with `hidden-until-hover`, not `opacity-0`, so a touch screen shows it.
- **Consistent**: new controls copy the shape, size, colors and states of their neighbors.
- **Stable**: adding a control must not shift or resize existing ones.
- **Shared primitives**: reuse the components in `src/frontend/components/ui/` before writing custom markup. Extend a primitive if it falls short, rather than forking a one-off.
- **Main actions**: the button of a main action wears `button-primary` (`app/globals.css`). No button is filled with `bg-ink`: on a dark theme that is a white button on a dark background.
- **Selection**: never a white or light border, ring or outline.
  - In a sidebar the open entry and a chosen option only have the brighter text (`text-ink`), all others are muted; the background never changes (`entryTitleClass` in `components/ui/ListRow.tsx`).
  - Elsewhere a soft fill (`bg-hover-strong` on a card).
- **Focus**: quiet, never an `ink` or `ink-muted` outline or border, which reads as a white border on a dark theme.
  - The keyboard ring is defined once (`:focus-visible` in `app/globals.css`): a control never gives it a color and adds no outline class, only an offset or a 2px width where it needs one.
  - A text field shows focus by its caret, at most with a `divider-strong` border, so a resting border is weaker (`divider`). A row of a list shows it by a soft fill, like its hover.
- **List fields**: a field that filters or names a list is a seamless line above it, without a box of its own, as in `CommandPicker`.
- **Floating surfaces**: `FloatingWindow` fills with `bg-card`, like sidebars and turn cards, never `bg-paper` (the app's background). Blocks inside them are `bg-surface` insets; menus are `bg-surface`.
  - `FloatingWindow` fills its text fields with `bg-surface` itself. A form sets no background: only a seamless search bar or inline editor sets `bg-transparent`.
  - A caller of `FloatingWindow` says what the window is (`title`, `icon`, `actions`, `onBack`, a `variant`), never how it looks: it takes no class.
  - By default a window has the app window's aspect ratio. A special size or look is a `variant` added to the primitive, not styling at the call.
  - Every window has the shared header (`WindowHeader`): icon, title, controls, close. Content that owns the header's controls renders it itself. Exceptions without a header, named by a `label` only: the variants `content` (an image), `menu` (the file-type choice) and `terminal`.
  - A small pop-up is a `FloatingWindow` too: variant `dialog` for a question or a few fields, `form` for a wider one. A yes/no question is `ConfirmDialog`.
- **Sidebars**: every sidebar is a `SidePanel` with a `SidePanelScroll` for its scrolling content. No hand-rolled `<aside>` panels.
  - One surface; sections are parted by the thin line (`SIDEBAR_LINE_CLASS`), which also cuts scrolling content. No fades.
  - The left one has no head: its content starts at the top, and the top bar's button opens and closes it. What belongs to a project (factory, findings) lies in the project's strip, what belongs to the whole app (memory, zettelkasten) and rarely used things in the settings menu.
  - Each of these is a mode: a list at the left, details at the right, a large view in the middle. Its shortcut or Escape closes all of it at once (`components/ui/snap-view/README.md`).
  - The factory keeps the inbox of sessions above its plans and opens the graph of its plans at the right; the analytics are the last line of its tree. A press on the inbox row of the session in front opens it on the plans of that session, and once open steps out like Escape; a session without factory work has no factory view: a press closes what covers its chat and an open factory, `Alt+P` does nothing, and the factory closes once such a session comes to the front. The project's strip opens the factory with all plans. Escape first closes the plan and agent pages, then the mode, and stops a running turn only after that.
  - A press selects and shows details; opening a session or leaving the view is a separate, named action.
  - Its entries are one of two: a line (`ListRow`: state dot, title, details, icon buttons) by default, or a `LibraryCard` when the entry needs a summary to be recognized: larger title, a summary of up to four lines, a quiet last line, no box and no line, only generous space between two entries.
  - An entry edited in place opens as an `EditorPage`: title, one line per property, content, without boxes around the fields.
  - What the right sidebar can open is a tab in its row, there before it is opened (`PanelLauncher`).
  - Closing a pinned tab there, by any button or key, leaves the sidebar as it was before the tab came to the front; a file opened from a link does not (`PinnedPanel` does it; open and toggle through `usePanelView`). A view that also fills the left sidebar closes on both sides at once.
  - A view with a navigation of its own (the diff's changed files) takes over the left sidebar while it shows (`components/ui/SidebarTakeover.tsx`), instead of a second list beside it. Its bar has a way back to the navigation.
  - The center is wide enough for its top bar or not there at all (`components/ui/center.ts`). In a narrow bar only the model name shrinks (`canShrink`), down to the width of the context use; the bar measures what that takes. Content dragged too wide, or in a window too narrow for both, takes its place, and Escape brings it back. A list in the left sidebar never does, nor what the app opens by itself, which gets slim instead. A session's diff takes it at once, as the user asked (`isCentered` of `PinnedPanel`), and its changed files leave the left sidebar as wide as it was. It stays a card of its own with the usual gap to the sidebar, where a panel dragged over the center joins it. Both go without their bars, also as the user asked: `d` closes the diff, Escape or dragging the edge brings the chat and the bars back. Touch keeps the bars.
  - A large view over the center is a `CenterCard` (`components/ui/CenterCard.tsx`), which the diffs of a session and of a project and the stage share: rounded, the usual gap on every side, sliding in from the right and back with its content, while the chat beneath fades.
  - Two surfaces that meet with no center between them look like one card: one shadow, square corners and a mere hairline where they meet.
    - The left sidebar and a right panel over the center (`isJoined` of `SidePanel`): their heads read as one bar.
  - Closing the last thing over a chat leads back to the default view: the left sidebar at its default width (after a diff as wide as before), open or shut as before, the right one collapsed with its tabs kept.
- **Bar and composer row of a session** show only what is read or changed daily, and exceptions such as `Read-only`. Cost and cached share stand in the composer row, as do the workspace's branch icon, the preview's eye and the factory icon, each only where the session has one.
- **Settings menu**: daily and taste choices first, what is set once behind `More settings`, and below the line the places it opens.
- **Rarely needed tools** of a bar fold behind one button that unfolds their icons sideways (`components/ui/UnfoldingTools.tsx`).
- **Accessible**: icon-only buttons have an `aria-label`. Keyboard focus is always visible.

## Hints

- Prefer intuitive, minimal UI over explanatory hints for every input or keybinding. Do not add routine helper text or instructional placeholders.
- Use consistent keybindings: Enter confirms, Esc cancels or closes, Shift+Enter inserts a newline in multiline inputs. The composer's markdown draft is the exception: Enter and Shift+Enter insert a newline, Ctrl+Enter sends. A block opened in rendered markdown is another: Enter continues the list or adds a line, Ctrl+Enter or leaving it saves; where the file is saved while typing, Esc closes it and keeps the text.
- A shortcut of a single key without a modifier goes through `usePlainKeys`. Taken: `f` click hints, `t` terminal; in a session `d` diff, `i` findings, `b` the agent's browser, `p` preview.
- Alt and a letter works from anywhere, also while typing: `a` sessions, `c` chats, `p` factory, `i` findings, `m` memory, `z` zettelkasten, `t` new tab, `w` close tab, `d` project dashboard, `v` factory cards, `s`, `o`, `x`, `r` for files and documents; beside a LaTeX file or notebook `1` opens and closes the chat, `2` shows the PDF or cells, `3` the editor; beside a Markdown file only `2`, which hides and shows it.
- Every canvas that pans and zooms takes its wheel from `useWheelGestures`, or from `listenToWheelGestures` (`lib/wheelGestures.ts`) outside React: two fingers on a trackpad pan, a pinch or a mouse wheel zooms. Two fingers on a touch screen come from `useTwoFingerGesture`, or from `listenToTwoFingerGesture` (`lib/twoFingerGesture.ts`). `useCameraGestures` joins both and adds the glide after a wheel zoom: a new surface starts there, also one drawn with React Flow (`flowCamera`). A PDF uses the same two, but a plain wheel scrolls it: only Ctrl/Cmd + wheel, a pinch and two fingers zoom.
- Keep accessible labels and meaningful errors, they are not instructional hints.
- No hover tooltips, except on rendered markdown, the state dot of a session (its finer state), the composer's send button (it names the send keys) and, approved by the user, the percentages of the sidebar's usage meters (a card at the cursor with the reset times and API credits, on touch by a tap).
- While the backend is unreachable, the composer refuses sends and new uploads and says so in a status line above the draft. One failing live stream does not block it. The sidebar foot and the mobile header show the state of the live streams.

## Custom theme

- The user can replace the palette (settings, "Theme"): every color a component paints comes from a role token, or it stays behind when the theme changes
- Code that reads colors itself (canvas, plots, diagrams, terminals) redraws on `usePaletteKey` as well as `useThemeName`
- The accent belongs to links, focus, selected text and the send button only. Red, yellow and blue mean danger, warning and work under way in every theme
- `src/frontend/lib/theme/customTheme.ts` derives the colors and keeps text readable on every level. It repeats values of `palette.css`: change both, a test compares them
