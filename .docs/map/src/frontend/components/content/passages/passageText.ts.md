# `src/frontend/components/content/passages/passageText.ts`

Gives the selected passage of rendered markdown as markdown for an agent to read.

Consumes:
- The markdown conversion of the current selection

Provides:
- Fenced code for a selection inside one code block, markdown otherwise
- Nothing when the selection reaches out of the container

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](../markdown/selectionToMarkdown.ts.md)
- [`src/frontend/components/content/passages/shownText.ts`](shownText.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/conversation/answerPassage.ts`](../../../features/conversation/answerPassage.ts.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../../features/factory/panel/BrainstormDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`passageText`](#interface-passageText) | function | ×2 | ×2 | The Markdown of `range`, the current selection, null when it reaches out of `container`. | `src/frontend/components/content/passages/passageText.ts:20-30` |

<a id="interface-passageText"></a>

**`passageText`** · `src/frontend/components/content/passages/passageText.ts:20-30` · function · ×2 files · ×2 uses

```ts
export function passageText(range: Range, container: HTMLElement): string | null
```

The Markdown of `range`, the current selection, null when it reaches out of `container`.
