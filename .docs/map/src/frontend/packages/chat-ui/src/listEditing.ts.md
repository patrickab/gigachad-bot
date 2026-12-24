# `src/frontend/packages/chat-ui/src/listEditing.ts`

Makes Enter and Tab continue, nest and end markdown lists while the user types.

The rules are computed on plain text, so ordinary textareas and the chat composer's CodeMirror editor share them; in the composer Shift+Enter takes the part of Enter, which sends the message there. A ready key handler applies them to textareas.

Provides:
- Text edits (range, replacement, caret) for Enter, Tab and Shift+Tab, null when the caret is in no list item
- A textarea key handler that reports whether it took the key
- The end position of the n-th list item's first line, ignoring items inside code fences; the end of the text when there is no such item

Invariants:
- Enter acts only with the caret at the end of the line
- An item that cannot move still answers with an empty edit, so Tab does not leave the field

Facts:
- Textarea edits go through the deprecated `execCommand`, the only way that keeps the field's undo history; without it an `input` event is sent so React notices
- Only the textarea handler checks for code fences: other editors calling the pure functions must check themselves
- Following items are not renumbered after an insert or move
- A nested numbered item starts again at one

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handleListKey`](#interface-handleListKey) | function | ×5 | ×4 | Handles Enter, Tab and Shift+Tab of a markdown textarea inside a list. True: the key was taken. | `src/frontend/packages/chat-ui/src/listEditing.ts:109-119` |
| [`TextEdit`](#interface-TextEdit) | interface | ×2 | ×1 | Replaces `from`-`to` with `insert`, the caret goes to `caret`. | `src/frontend/packages/chat-ui/src/listEditing.ts:8` |
| [`itemEnd`](#interface-itemEnd) | function | ×2 | ×1 | The end of the `index`-th list item's first line in `text`, or the end of `text`. | `src/frontend/packages/chat-ui/src/listEditing.ts:21-31` |
| [`listEnter`](#interface-listEnter) | function | ×2 | ×1 | What Enter does with the caret at the end of a list item, null outside of one. | `src/frontend/packages/chat-ui/src/listEditing.ts:64-71` |
| [`listTab`](#interface-listTab) | function | ×2 | ×2 | What Tab (`outdent`: Shift+Tab) does in a list item, null outside of one. An item that can't move answers an edit… | `src/frontend/packages/chat-ui/src/listEditing.ts:74-89` |

<a id="interface-handleListKey"></a>

**`handleListKey`** · `src/frontend/packages/chat-ui/src/listEditing.ts:109-119` · function · ×5 files · ×4 uses

```ts
export function handleListKey(event: KeyboardEvent<HTMLTextAreaElement>): boolean
```

Handles Enter, Tab and Shift+Tab of a markdown textarea inside a list. True: the key was taken.

<a id="interface-TextEdit"></a>

**`TextEdit`** · `src/frontend/packages/chat-ui/src/listEditing.ts:8` · interface · ×2 files · ×1 uses

```ts
export interface TextEdit
```

Replaces `from`-`to` with `insert`, the caret goes to `caret`.

<a id="interface-itemEnd"></a>

**`itemEnd`** · `src/frontend/packages/chat-ui/src/listEditing.ts:21-31` · function · ×2 files · ×1 uses

```ts
export function itemEnd(text: string, index: number): number
```

The end of the `index`-th list item's first line in `text`, or the end of `text`.

<a id="interface-listEnter"></a>

**`listEnter`** · `src/frontend/packages/chat-ui/src/listEditing.ts:64-71` · function · ×2 files · ×1 uses

```ts
export function listEnter(text: string, cursor: number): TextEdit | null
```

What Enter does with the caret at the end of a list item, null outside of one.

<a id="interface-listTab"></a>

**`listTab`** · `src/frontend/packages/chat-ui/src/listEditing.ts:74-89` · function · ×2 files · ×2 uses

```ts
export function listTab(text: string, cursor: number, outdent: boolean): TextEdit | null
```

What Tab (`outdent`: Shift+Tab) does in a list item, null outside of one. An item that can't move answers an edit without change.
