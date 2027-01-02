# `src/frontend/components/content/WholeOutput.tsx`

Fetches the full text of a shortened tool output and hands it to what displays it.

Consumes:
- The backend's read of one tool call's output by thread and call id

Provides:
- The shortened text until the full one arrives, and when the read fails

Facts:
- It reads when it mounts, so it is rendered only once the user opened the row
- The load key is split at its first space, so a thread id must contain none

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../../features/conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/ToolRowFrame.tsx`](../../features/conversation/tools/ToolRowFrame.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WholeOutput`](#interface-WholeOutput) | function | ×3 | ×6 |  | `src/frontend/components/content/WholeOutput.tsx:10-18` |

<a id="interface-WholeOutput"></a>

**`WholeOutput`** · `src/frontend/components/content/WholeOutput.tsx:10-18` · function · ×3 files · ×6 uses

```tsx
export function WholeOutput({ text, shortened, children }: {
  text: string
  shortened: ShortenedOutput | undefined
  children: (text: string) => ReactNode
})
```
