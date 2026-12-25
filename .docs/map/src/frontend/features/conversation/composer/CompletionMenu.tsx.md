# `src/frontend/features/conversation/composer/CompletionMenu.tsx`

The menu above the message box: suggestions while typing, or a choice the typed text filters.

Suggestions are for example an agent's commands and files. A choice is a question such as an agent extension's selection, answered through the message box.

Consumes:
- The owner's suggestion function or list of choices, an optional note per draft, and the editor's key events

Provides:
- The menu and its keyboard control for both uses
- A status line under the suggestions that stays visible however far they scroll, and keeps the menu open without any
- The contract a suggestion source has to meet

Invariants:
- Only the answer to the latest text shows; a new edit drops one still on its way
- While a choice is open, plain Enter never sends the draft, which is only its filter
- With a note but no suggestions the menu takes no keys, so Enter still sends
- The status line stays outside the scrolling list, else a long list hides it below the fold

Facts:
- Pressing the mouse on a row must not take focus from the draft, whose blur closes the menu
- Applying a suggestion counts as typing, so choosing a directory asks again for its contents
- A new suggestion or note function answers the open query again, so both must be stable between renders

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/ui/ComposerEditor.tsx`](../../../components/ui/ComposerEditor.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useLatestRequest.ts`](../../../hooks/useLatestRequest.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../../pi/composerInput.ts.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](../../pi/useSkillCommands.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CompleteDraft`](#interface-CompleteDraft) | type | ×3 | ×3 | Suggestions for `text` with the caret at `caret`, empty for none. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:29` |
| [`DraftPicker`](#interface-DraftPicker) | interface | ×2 | ×2 | A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:116-121` |
| [`CompletionMenu`](#interface-CompletionMenu) | function | ×1 | ×2 | List above the composer, keyboard state from `useCompletions` or `useDraftPicker`. `emptyText` or `note` keep it open… | `src/frontend/features/conversation/composer/CompletionMenu.tsx:164-205` |
| [`ComposerCompletion`](#interface-ComposerCompletion) | interface | ×1 | ×3 | One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:21-26` |
| [`useCompletions`](#interface-useCompletions) | function | ×1 | ×1 | Suggestion state for a composer's draft editor. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:43-99` |
| [`useDraftPicker`](#interface-useDraftPicker) | function | ×1 | ×1 | Keyboard state of a `DraftPicker` over the draft `text`: arrows move, Enter picks, Escape cancels, `onSettled` follows… | `src/frontend/features/conversation/composer/CompletionMenu.tsx:129-161` |
| [`MenuItem`](#interface-MenuItem) | interface | ×0 | ×0 | One row of the menu above the composer. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:12-18` |
| [`PickerItem`](#interface-PickerItem) | interface | ×0 | ×0 | A row of a `DraftPicker`, `key` identifies the pick. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:102-104` |

<a id="interface-CompleteDraft"></a>

**`CompleteDraft`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:29` · type · ×3 files · ×3 uses

```tsx
export type CompleteDraft
```

Suggestions for `text` with the caret at `caret`, empty for none.

<a id="interface-DraftPicker"></a>

**`DraftPicker`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:116-121` · interface · ×2 files · ×2 uses

```tsx
export interface DraftPicker
```

A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`.

Attributes
----------
label : string
    Accessible name of the menu.
items : (query: string) => PickerItem[]
    Rows matching the draft, best first.

<a id="interface-CompletionMenu"></a>

**`CompletionMenu`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:164-205` · function · ×1 files · ×2 uses

```tsx
export function CompletionMenu<Item extends MenuItem>({ items, activeIndex, onHover, onApply, label = "Suggestions", emptyText, note }: {
  items: Item[]
  activeIndex: number
  onHover: (index: number) => void
  onApply: (item: Item) => void
  label?: string
  emptyText?: string
  /** A status line under the rows, visible however far they scroll. */
  note?: string
})
```

List above the composer, keyboard state from `useCompletions` or `useDraftPicker`. `emptyText` or `note` keep it open without rows.

<a id="interface-ComposerCompletion"></a>

**`ComposerCompletion`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:21-26` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`.

<a id="interface-useCompletions"></a>

**`useCompletions`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:43-99` · function · ×1 files · ×1 uses

```tsx
export function useCompletions(complete: CompleteDraft | undefined, editorRef: RefObject<ComposerEditorHandle | null>, noteFor?: (text: string) => string | undefined)
```

Suggestion state for a composer's draft editor.

- `request` after every edit, debounced, only the latest answer shows
- `handleKey` drives the open menu (arrows, Enter/Tab apply) and reports whether it took the key; Escape closes it through an escape layer
- Applying edits the draft like typing, so the owner's `onChange` asks again: a directory keeps the menu open for its contents
- A new `complete` or `noteFor` (its source loaded more) answers the open query again; without a `complete` no menu shows
- `noteFor` gives a line shown under the suggestions for a draft, also when there are none

<a id="interface-useDraftPicker"></a>

**`useDraftPicker`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:129-161` · function · ×1 files · ×1 uses

```tsx
export function useDraftPicker(picker: DraftPicker | undefined, text: string, focusDraft: () => void, onSettled: () => void)
```

Keyboard state of a `DraftPicker` over the draft `text`: arrows move, Enter picks, Escape cancels, `onSettled` follows either.

- Takes every Enter while open, so the draft (the picker's query) is never sent
- Focuses the draft when the picker opens: the send that triggered it may have disabled, and so blurred, the editor

<a id="interface-MenuItem"></a>

**`MenuItem`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:12-18` · interface · ×0 files · ×0 uses

```tsx
export interface MenuItem
```

One row of the menu above the composer.

<a id="interface-PickerItem"></a>

**`PickerItem`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:102-104` · interface · ×0 files · ×0 uses

```tsx
export interface PickerItem extends MenuItem
```

A row of a `DraftPicker`, `key` identifies the pick.
