# `src/frontend/components/ui/composerEditor`

Editor extensions for markdown text fields: colours, rendered formulas and typing aids while text is written.

The message box and the in-place editing of rendered markdown load the same setup from here (`markdownDraft.ts`), so writing behaves alike in both. It joins the markdown language, undo and three extensions for colours, formulas and typing aids. They change how the text looks and how keys behave, but colours and rendered formulas never alter it. All three read the editor's markdown syntax tree to spare code: formulas and word marks skip inline code and code blocks, the typing aids only code blocks.

The message box alone also handles keys that arrive faster than the screen redraws, as a dictation program types them (`typingBurst.ts`): each changes the editor's state, with the same typing aids, and is reported at once, while the editor draws them together in the next frame.

## Boundaries

- Keys handled here run at high precedence, so a field's own keys, such as the message box's Enter for sending, need the highest
- Live math takes its single-dollar rule from the markdown renderer (src/frontend/components/content/markdown/math.ts), so a change to that rule reaches drafts too
- List continuation follows the shared rule of the chat UI package, which plain text fields use too

## Parent

- [`src/frontend/components/ui/`](../ui.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`composerHighlighting.ts`](composerEditor/composerHighlighting.ts.md) | Colours the message draft as markdown while typing and marks skills, commands and file mentions in it. |
| [`liveMath.ts`](composerEditor/liveMath.ts.md)                         | Shows dollar-delimited formulas in the message draft rendered, and as source while the cursor touches them. |
| [`markdownDraft.ts`](composerEditor/markdownDraft.ts.md)               | The markdown editing setup shared by the message box and the in-place editing of rendered text. |
| [`markdownEditing.ts`](composerEditor/markdownEditing.ts.md)           | Typing aids for the message draft: list continuation and indenting, bracket pairs, wrapping and code fences. |
| [`markdownLanguage.ts`](composerEditor/markdownLanguage.ts.md)         | The markdown language of the draft fields, which loads the grammar of a code fence or HTML tag only when one appears. |
| [`typingBurst.ts`](composerEditor/typingBurst.ts.md)                   | Joins keys that arrive faster than pictures, as a dictation program types them: each changes the editor's state and is… |

## Imports from

- [`src/frontend/components/content/markdown/`](../content/markdown.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/components/content/markdown/`](../content/markdown.md)
- [`src/frontend/components/ui/`](../ui.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MARKDOWN_DRAFT`](composerEditor/markdownDraft.ts.md#interface-MARKDOWN_DRAFT) | constant | ×2 | ×2 | Its keys run at `Prec.high`: a field's own keys need `Prec.highest` to come first. | `src/frontend/components/ui/composerEditor/markdownDraft.ts:33-43` |
| [`TypingBurst`](composerEditor/typingBurst.ts.md#interface-TypingBurst) | class | ×1 | ×3 | The keys of one editor that are typed but not drawn. Whoever reads or changes `view` itself calls `draw` first. | `src/frontend/components/ui/composerEditor/typingBurst.ts:18-84` |
| [`composerCommandNames`](composerEditor/composerHighlighting.ts.md#interface-composerCommandNames) | constant | ×1 | ×1 | The names shown as commands (`/compact`) and, with the prefix `skill:`, as skills (`$review` opening the draft). | `src/frontend/components/ui/composerEditor/composerHighlighting.ts:9-12` |
| [`continueListOrBreakLine`](composerEditor/markdownEditing.ts.md#interface-continueListOrBreakLine) | function | ×1 | ×1 | Starts the next item in a list, else a new line. | `src/frontend/components/ui/composerEditor/markdownEditing.ts:40-42` |
| [`mathRanges`](composerEditor/liveMath.ts.md#interface-mathRanges) | function | ×1 | ×1 | The formulas outside of code, in document order. | `src/frontend/components/ui/composerEditor/liveMath.ts:54-62` |
| [`reportedTyping`](composerEditor/typingBurst.ts.md#interface-reportedTyping) | constant | ×1 | ×1 | Marks a change of the editor that `onTyped` has already reported. | `src/frontend/components/ui/composerEditor/typingBurst.ts:15` |

**`MARKDOWN_DRAFT`** · `src/frontend/components/ui/composerEditor/markdownDraft.ts:33-43` · constant · ×2 files · ×2 uses

```ts
export const MARKDOWN_DRAFT: Extension[]
```

Its keys run at `Prec.high`: a field's own keys need `Prec.highest` to come first.

**`TypingBurst`** · `src/frontend/components/ui/composerEditor/typingBurst.ts:18-84` · class · ×1 files · ×3 uses

```ts
export class TypingBurst
```

The keys of one editor that are typed but not drawn. Whoever reads or changes `view` itself calls `draw` first.

**`composerCommandNames`** · `src/frontend/components/ui/composerEditor/composerHighlighting.ts:9-12` · constant · ×1 files · ×1 uses

```ts
export const composerCommandNames
```

The names shown as commands (`/compact`) and, with the prefix `skill:`, as skills (`$review` opening the draft).

**`continueListOrBreakLine`** · `src/frontend/components/ui/composerEditor/markdownEditing.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function continueListOrBreakLine(view: EditorView): boolean
```

Starts the next item in a list, else a new line.

**`mathRanges`** · `src/frontend/components/ui/composerEditor/liveMath.ts:54-62` · function · ×1 files · ×1 uses

```ts
export function mathRanges(state: EditorState): MathRange[]
```

The formulas outside of code, in document order.

**`reportedTyping`** · `src/frontend/components/ui/composerEditor/typingBurst.ts:15` · constant · ×1 files · ×1 uses

```ts
export const reportedTyping
```

Marks a change of the editor that `onTyped` has already reported.
