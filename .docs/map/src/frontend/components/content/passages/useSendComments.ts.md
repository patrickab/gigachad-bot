# `src/frontend/components/content/passages/useSendComments.ts`

Sends all waiting comments of one recipient to the agent as a single message.

Consumes:
- The comment store
- The caller's submit, and an optional preparation such as saving the text first

Provides:
- A send action with its busy state

Invariants:
- Comments are removed only after submit reports that the agent has the message

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/passages/commentStore.ts`](commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](passage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/latex/LatexComments.tsx`](../../../features/latex/LatexComments.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSendComments`](#interface-useSendComments) | function | ×3 | ×3 | `prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message. | `src/frontend/components/content/passages/useSendComments.ts:10-31` |

<a id="interface-useSendComments"></a>

**`useSendComments`** · `src/frontend/components/content/passages/useSendComments.ts:10-31` · function · ×3 files · ×3 uses

```ts
export function useSendComments(recipient: string, { prepare, submit, onError }: {
  prepare?: () => Promise<void>
  submit: (message: string) => Promise<boolean>
  onError: (message: string | null) => void
})
```

`prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message.
