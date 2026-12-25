# `src/frontend/components/ui/composerEditor`

Editor extensions for the message box: markdown colours, rendered formulas and typing aids while a draft is written.

The text editor of the message box, one level up, loads these three independent extensions. They change how the draft looks and how keys behave, but colours and rendered formulas never alter its text. All three read the editor's markdown syntax tree to spare code: formulas and word marks skip inline code and code blocks, the typing aids only code blocks.

## Boundaries

- Keys handled here rank below the message box's own, which keep plain Enter for sending
- Live math takes its single-dollar rule from the markdown renderer (src/frontend/components/content/markdown/math.ts), so a change to that rule reaches drafts too
- List continuation follows the shared rule of the chat UI package, which plain text fields use too

## Parent

- [`src/frontend/components/ui/`](../ui.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`composerHighlighting.ts`](composerEditor/composerHighlighting.ts.md) | Colours the message draft as markdown while typing and marks skills, commands and file mentions in it. |
| [`liveMath.ts`](composerEditor/liveMath.ts.md)                         | Shows dollar-delimited formulas in the message draft rendered, and as source while the cursor touches them. |
| [`markdownEditing.ts`](composerEditor/markdownEditing.ts.md)           | Typing aids for the message draft: list continuation and indenting, bracket pairs, wrapping and code fences. |

## Imports from

- [`src/frontend/components/content/markdown/`](../content/markdown.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/components/ui/`](../ui.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`composerCommandNames`](composerEditor/composerHighlighting.ts.md#interface-composerCommandNames) | constant | ×1 | ×1 |  | `src/frontend/components/ui/composerEditor/composerHighlighting.ts:19-22` |
| [`composerHighlighting`](composerEditor/composerHighlighting.ts.md#interface-composerHighlighting) | function | ×1 | ×1 | Markdown syntax colours plus skill, command and mention tokens for the composer. | `src/frontend/components/ui/composerEditor/composerHighlighting.ts:193-195` |
| [`liveMath`](composerEditor/liveMath.ts.md#interface-liveMath) | function | ×1 | ×1 | Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it. | `src/frontend/components/ui/composerEditor/liveMath.ts:136-138` |
| [`markdownEditing`](composerEditor/markdownEditing.ts.md#interface-markdownEditing) | function | ×1 | ×1 | Editing keys and typing aids for markdown in the composer. | `src/frontend/components/ui/composerEditor/markdownEditing.ts:27-36` |

**`composerCommandNames`** · `src/frontend/components/ui/composerEditor/composerHighlighting.ts:19-22` · constant · ×1 files · ×1 uses

```ts
export const composerCommandNames
```

**`composerHighlighting`** · `src/frontend/components/ui/composerEditor/composerHighlighting.ts:193-195` · function · ×1 files · ×1 uses

```ts
export function composerHighlighting(): Extension
```

Markdown syntax colours plus skill, command and mention tokens for the composer.

**`liveMath`** · `src/frontend/components/ui/composerEditor/liveMath.ts:136-138` · function · ×1 files · ×1 uses

```ts
export function liveMath(): Extension
```

Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it.

**`markdownEditing`** · `src/frontend/components/ui/composerEditor/markdownEditing.ts:27-36` · function · ×1 files · ×1 uses

```ts
export function markdownEditing(): Extension
```

Editing keys and typing aids for markdown in the composer.
