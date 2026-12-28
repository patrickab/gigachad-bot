# `src/frontend/features/conversation/composer/CompletionMenu.tsx`

The menu above a message draft: suggestions while typing, or a choice the draft filters, with its keyboard handling.

Consumes:
- A completion function for the draft and its caret
- The composer editor's key events

Provides:
- Suggestion state and rows, applying a suggestion, and the draft picker

Invariants:
- Only the answer to the latest request shows

Facts:
- Suggestions are requested 80 ms after an edit
- Applying a suggestion edits the draft like typing, so suggestions are asked again and a directory keeps the menu open

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/ui/ComposerEditor.tsx`](../../../components/ui/ComposerEditor.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useLatestRequest.ts`](../../../hooks/useLatestRequest.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/useChatSkills.ts`](../../chat/useChatSkills.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../../pi/composerInput.ts.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](../../pi/useSkillCommands.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CompleteDraft`](#interface-CompleteDraft) | type | ×4 | ×5 |  | `src/frontend/features/conversation/composer/CompletionMenu.tsx:26` |
| [`DraftPicker`](#interface-DraftPicker) | interface | ×2 | ×2 | A choice the draft filters, shown instead of suggestions. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:100-107` |
| [`CompletionMenu`](#interface-CompletionMenu) | function | ×1 | ×2 | The list above the composer; `emptyText` or `note` keep it open without rows. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:146-186` |
| [`ComposerCompletion`](#interface-ComposerCompletion) | interface | ×1 | ×3 | Applying it replaces `from` to `to` of the draft with `insert`, caret at `from + caretOffset`. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:19-24` |
| [`useCompletions`](#interface-useCompletions) | function | ×1 | ×1 | Suggestions for a draft: `request` them after every edit, only the latest answer shows. | `src/frontend/features/conversation/composer/CompletionMenu.tsx:38-93` |
| [`useDraftPicker`](#interface-useDraftPicker) | function | ×1 | ×1 | Keyboard state of `picker` over the draft `text`: arrows move, Enter picks, Escape cancels, `onSettled` follows either.… | `src/frontend/features/conversation/composer/CompletionMenu.tsx:110-143` |
| [`MenuItem`](#interface-MenuItem) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/composer/CompletionMenu.tsx:10-16` |
| [`PickerItem`](#interface-PickerItem) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/composer/CompletionMenu.tsx:95-97` |

<a id="interface-CompleteDraft"></a>

**`CompleteDraft`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:26` · type · ×4 files · ×5 uses

```tsx
export type CompleteDraft
```

<a id="interface-DraftPicker"></a>

**`DraftPicker`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:100-107` · interface · ×2 files · ×2 uses

```tsx
export interface DraftPicker
```

A choice the draft filters, shown instead of suggestions.

<a id="interface-CompletionMenu"></a>

**`CompletionMenu`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:146-186` · function · ×1 files · ×2 uses

```tsx
export function CompletionMenu<Item extends MenuItem>({ items, activeIndex, onHover, onApply, label = "Suggestions", emptyText, note }: {
  items: Item[]
  activeIndex: number
  onHover: (index: number) => void
  onApply: (item: Item) => void
  label?: string
  emptyText?: string
  note?: string
})
```

The list above the composer; `emptyText` or `note` keep it open without rows.

<a id="interface-ComposerCompletion"></a>

**`ComposerCompletion`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:19-24` · interface · ×1 files · ×3 uses

```tsx
export interface ComposerCompletion extends MenuItem
```

Applying it replaces `from` to `to` of the draft with `insert`, caret at `from + caretOffset`.

<a id="interface-useCompletions"></a>

**`useCompletions`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:38-93` · function · ×1 files · ×1 uses

```tsx
export function useCompletions(complete: CompleteDraft | undefined, editorRef: RefObject<ComposerEditorHandle | null>, noteFor?: (text: string) => string | undefined)
```

Suggestions for a draft: `request` them after every edit, only the latest answer shows.

- `handleKey` drives the open menu and reports whether it took the key; Escape closes it
- A new `complete` or `noteFor` answers the open request again
- `noteFor` gives a line under the suggestions, also when there are none

<a id="interface-useDraftPicker"></a>

**`useDraftPicker`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:110-143` · function · ×1 files · ×1 uses

```tsx
export function useDraftPicker(picker: DraftPicker | undefined, text: string, focusDraft: () => void, onSettled: () => void)
```

Keyboard state of `picker` over the draft `text`: arrows move, Enter picks, Escape cancels, `onSettled` follows either. While open it takes every Enter, so the draft is never sent.

<a id="interface-MenuItem"></a>

**`MenuItem`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:10-16` · interface · ×0 files · ×0 uses

```tsx
export interface MenuItem
```

<a id="interface-PickerItem"></a>

**`PickerItem`** · `src/frontend/features/conversation/composer/CompletionMenu.tsx:95-97` · interface · ×0 files · ×0 uses

```tsx
export interface PickerItem extends MenuItem
```
