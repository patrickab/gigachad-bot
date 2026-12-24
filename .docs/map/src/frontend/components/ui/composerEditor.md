# `src/frontend/components/ui/composerEditor`

?

## Parent

- [`src/frontend/components/ui/`](../ui.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`composerHighlighting.ts`](composerEditor/composerHighlighting.ts.md) | Colours the message draft as markdown while typing and marks skills, commands and file mentions in it. |
| [`liveMath.ts`](composerEditor/liveMath.ts.md)                         | Shows dollar-delimited formulas in the message draft rendered, and as source while the cursor touches them. |
| [`markdownEditing.ts`](composerEditor/markdownEditing.ts.md)           | Typing aids for the message draft: list continuation and indenting, bracket pairs, wrapping and code fences. |

## Imports from

- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/components/ui/`](../ui.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`composerCommandNames`](composerEditor/composerHighlighting.ts.md#interface-composerCommandNames) | constant | ×1 | ×1 |  | `src/frontend/components/ui/composerEditor/composerHighlighting.ts:19-22` |
| [`composerHighlighting`](composerEditor/composerHighlighting.ts.md#interface-composerHighlighting) | function | ×1 | ×1 | Markdown syntax colours plus skill, command and mention tokens for the composer. | `src/frontend/components/ui/composerEditor/composerHighlighting.ts:193-195` |
| [`liveMath`](composerEditor/liveMath.ts.md#interface-liveMath) | function | ×1 | ×1 | Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it. | `src/frontend/components/ui/composerEditor/liveMath.ts:149-151` |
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

**`liveMath`** · `src/frontend/components/ui/composerEditor/liveMath.ts:149-151` · function · ×1 files · ×1 uses

```ts
export function liveMath(): Extension
```

Render `$…$` and `$$…$$` math with KaTeX while no cursor or selection touches it.

**`markdownEditing`** · `src/frontend/components/ui/composerEditor/markdownEditing.ts:27-36` · function · ×1 files · ×1 uses

```ts
export function markdownEditing(): Extension
```

Editing keys and typing aids for markdown in the composer.
