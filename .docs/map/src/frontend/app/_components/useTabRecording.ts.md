# `src/frontend/app/_components/useTabRecording.ts`

What a tab tells the performance records (`lib/perf`) while it is in front: its surface, and once the content of the…

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../../features/factory/items.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTabRecording`](#interface-useTabRecording) | function | ×1 | ×1 | Record the enclosing tab while it is in front, `main` being the element that holds its surface. | `src/frontend/app/_components/useTabRecording.ts:67-83` |

<a id="interface-useTabRecording"></a>

**`useTabRecording`** · `src/frontend/app/_components/useTabRecording.ts:67-83` · function · ×1 files · ×1 uses

```ts
export function useTabRecording(main: HTMLElement | null, { isEmptyChat, isChatLoading }: { isEmptyChat: boolean; isChatLoading: boolean })
```

Record the enclosing tab while it is in front, `main` being the element that holds its surface.
