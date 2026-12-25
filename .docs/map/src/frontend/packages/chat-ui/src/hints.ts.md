# `src/frontend/packages/chat-ui/src/hints.ts`

Keyboard navigation like Vimium: pressing `f` labels the visible, enabled clickables, typing a label activates it.

The app shell installs it once for the whole page. It works on the DOM alone, so features need no code of their own for their buttons and links to get labels.

Consumes:
- The Popover API and `checkVisibility` (Chrome 114, Firefox 125, Safari 17.4)
- `hints.css` for the look of the labels
- The `data-terminal` attribute, by which an element claims every key typed inside it

Provides:
- Labels where none is the start of another, so a full label activates at once without Enter
- A cleanup function that removes the listener and any open labels

Invariants:
- It imports nothing, so script and stylesheet can be copied into any web app
- `f` opens nothing inside text entry, inside `[data-terminal]` or when another handler already took the key

State:
- At most one open hint session per installation, held in its closure

Facts:
- The listener runs in the window's capture phase, so an element cannot keep `f` by stopping the event itself: it needs `data-terminal`
- Text fields get focus, everything else a click: focusing a button from a key press would leave a lasting focus ring
- An element counts as visible only if the middle of its on-screen part is not covered
- Label positions are fixed when the labels open; scrolling by script does not move or close them
- While labels are open, keys pressed without Ctrl, Alt or Meta are swallowed, also those matching no label; lone modifier keys and IME composition pass
- A custom clickable gets a label only with a listed role, a non-negative tabindex or a native clickable tag

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`installClickHints`](#interface-installClickHints) | function | ×1 | ×1 | Listen for `f` on this window until the returned cleanup runs. | `src/frontend/packages/chat-ui/src/hints.ts:190-207` |
| [`hintLabels`](#interface-hintLabels) | function | ×0 | ×0 | Prefix-free labels for `count` targets, as short as the alphabet allows. | `src/frontend/packages/chat-ui/src/hints.ts:54-62` |

<a id="interface-installClickHints"></a>

**`installClickHints`** · `src/frontend/packages/chat-ui/src/hints.ts:190-207` · function · ×1 files · ×1 uses

```ts
export function installClickHints(): () => void
```

Listen for `f` on this window until the returned cleanup runs.

<a id="interface-hintLabels"></a>

**`hintLabels`** · `src/frontend/packages/chat-ui/src/hints.ts:54-62` · function · ×0 files · ×0 uses

```ts
export function hintLabels(count: number, alphabet = HINT_ALPHABET): string[]
```

Prefix-free labels for `count` targets, as short as the alphabet allows.

>>> hintLabels(3, "ab")
["b", "aa", "ab"]
