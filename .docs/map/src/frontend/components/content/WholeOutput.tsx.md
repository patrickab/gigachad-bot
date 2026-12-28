# `src/frontend/components/content/WholeOutput.tsx`

Hands the whole text of a shortened tool output to its children, and the shortened one until it arrives or when the…

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../../features/conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](../../features/pi/FactoryTool.tsx.md)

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
