# `src/frontend/app/_components/useTabRecording.ts`

Reports to the performance records which screen the front tab shows and when the app has finished loading.

Consumes:
- The tab context, a thread's live state and the frontend's performance module
- The table of item kinds, which names the surface of each kind of item

Provides:
- The shown surface while a tab is in front
- One `app_load` timing per page load, when the first tab's content is there

Invariants:
- `main` is passed as state: it arrives in the commit that replaces the blank start tab, which never counts as loaded

Facts:
- Content counts as drawn once the workspace surface has children and no loading placeholder; a thread tab waits for its live state instead
- A tab without an item counts as the `start` surface only while its chat is empty
- A new kind of tab item gets its surface name in the item kinds table, which answers null where the item's view names it itself

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](../../features/navigation/itemKinds.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTabRecording`](#interface-useTabRecording) | function | ×1 | ×1 | Record the enclosing tab while it is in front, `main` being the element that holds its surface. | `src/frontend/app/_components/useTabRecording.ts:49-66` |

<a id="interface-useTabRecording"></a>

**`useTabRecording`** · `src/frontend/app/_components/useTabRecording.ts:49-66` · function · ×1 files · ×1 uses

```ts
export function useTabRecording(main: HTMLElement | null, { isEmptyChat, isChatLoading }: { isEmptyChat: boolean; isChatLoading: boolean })
```

Record the enclosing tab while it is in front, `main` being the element that holds its surface.
- `main` must be state: it arrives in the commit that replaces the blank tab of the start, which never counts as loaded
