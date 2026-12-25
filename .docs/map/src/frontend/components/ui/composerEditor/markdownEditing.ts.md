# `src/frontend/components/ui/composerEditor/markdownEditing.ts`

Typing aids for the message draft: list continuation and indenting, bracket pairs, wrapping and code fences.

Consumes:
- The list editing rule of the chat UI package, shared with the app's plain text fields
- The markdown language's syntax tree and the editor's undo history

Provides:
- Shift+Enter continues a list or breaks the line; Tab and Shift+Tab change a list item's level
- Typing a bracket or formatting character over a selection wraps it

Invariants:
- Each aid is one transaction, so one undo takes it back
- Its keys rank below the composer's own, which keep plain Enter for sending
- Nothing pairs or continues lists inside a code block

Facts:
- A dollar sign is never closed automatically, it only wraps a selection
- Pairs are inserted only before whitespace, a closing character or the line's end, so they never swallow following text
- List keys apply to a single cursor without a selection; otherwise Tab is left to the browser

## Directory

- [`src/frontend/components/ui/composerEditor/`](../composerEditor.md)

## Imports

- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/BlockLayer.tsx`](../../content/markdown/BlockLayer.tsx.md)
- [`src/frontend/components/ui/composerEditor/markdownDraft.ts`](markdownDraft.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`continueListOrBreakLine`](#interface-continueListOrBreakLine) | function | ×1 | ×1 | The line break of a markdown field: the next item in a list, else a new line. | `src/frontend/components/ui/composerEditor/markdownEditing.ts:46-48` |
| [`markdownEditing`](#interface-markdownEditing) | function | ×1 | ×1 | Editing keys and typing aids for markdown in the composer. | `src/frontend/components/ui/composerEditor/markdownEditing.ts:27-36` |

<a id="interface-continueListOrBreakLine"></a>

**`continueListOrBreakLine`** · `src/frontend/components/ui/composerEditor/markdownEditing.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function continueListOrBreakLine(view: EditorView): boolean
```

The line break of a markdown field: the next item in a list, else a new line.

<a id="interface-markdownEditing"></a>

**`markdownEditing`** · `src/frontend/components/ui/composerEditor/markdownEditing.ts:27-36` · function · ×1 files · ×1 uses

```ts
export function markdownEditing(): Extension
```

Editing keys and typing aids for markdown in the composer.
