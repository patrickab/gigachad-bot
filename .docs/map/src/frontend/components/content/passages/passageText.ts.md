# `src/frontend/components/content/passages/passageText.ts`

The selected passage of rendered Markdown as the agent reads it: Markdown, with formulas and code as their source.

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](../markdown/selectionToMarkdown.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/conversation/answerPassage.ts`](../../../features/conversation/answerPassage.ts.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../../features/factory/panel/BrainstormDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`passageText`](#interface-passageText) | function | ×2 | ×2 | The Markdown of `range`, the current selection, null when it reaches out of `container`. | `src/frontend/components/content/passages/passageText.ts:21-31` |
| [`elementOf`](#interface-elementOf) | constant | ×1 | ×1 |  | `src/frontend/components/content/passages/passageText.ts:5` |

<a id="interface-passageText"></a>

**`passageText`** · `src/frontend/components/content/passages/passageText.ts:21-31` · function · ×2 files · ×2 uses

```ts
export function passageText(range: Range, container: HTMLElement): string | null
```

The Markdown of `range`, the current selection, null when it reaches out of `container`.

<a id="interface-elementOf"></a>

**`elementOf`** · `src/frontend/components/content/passages/passageText.ts:5` · constant · ×1 files · ×1 uses

```ts
export const elementOf
```
