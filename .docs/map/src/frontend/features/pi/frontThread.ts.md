# `src/frontend/features/pi/frontThread.ts`

The agent thread in front, for the overviews of the left sidebar, which lie outside of every tab: whose repository and…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](findings/FindingsOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`frontThread`](#interface-frontThread) | constant | ×4 | ×5 |  | `src/frontend/features/pi/frontThread.ts:23` |
| [`FrontThread`](#interface-FrontThread) | interface | ×1 | ×2 |  | `src/frontend/features/pi/frontThread.ts:12-21` |
| [`PublishFrontThread`](#interface-PublishFrontThread) | function | ×1 | ×2 | Publishes its thread while the tab around it is active. Rendered inside the tab's file panel. `insert` must be stable. | `src/frontend/features/pi/frontThread.ts:26-43` |

<a id="interface-frontThread"></a>

**`frontThread`** · `src/frontend/features/pi/frontThread.ts:23` · constant · ×4 files · ×5 uses

```ts
export const frontThread
```

<a id="interface-FrontThread"></a>

**`FrontThread`** · `src/frontend/features/pi/frontThread.ts:12-21` · interface · ×1 files · ×2 uses

```ts
export interface FrontThread
```

<a id="interface-PublishFrontThread"></a>

**`PublishFrontThread`** · `src/frontend/features/pi/frontThread.ts:26-43` · function · ×1 files · ×2 uses

```ts
export function PublishFrontThread({ threadId, repo, insert }: Omit<FrontThread, "openFile">): null
```

Publishes its thread while the tab around it is active. Rendered inside the tab's file panel. `insert` must be stable.
