# `src/frontend/features/pi/projectThread.ts`

Tells a project-wide mode, such as the factory, which agent thread it works with.

Consumes:
- The repository the mode was opened for, the thread in front and the known repositories

Provides:
- The thread in front while it belongs to the mode's project, else a not-yet-started thread of that project whose text goes into a new session, else null

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/pi/composerInput.ts`](composerInput.ts.md)
- [`src/frontend/features/pi/frontThread.ts`](frontThread.ts.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](findings/FindingsOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useProjectThread`](#interface-useProjectThread) | function | ×2 | ×2 | Null without a project and without a thread. Text for a project without its thread in front goes into a new session. | `src/frontend/features/pi/projectThread.ts:15-32` |

<a id="interface-useProjectThread"></a>

**`useProjectThread`** · `src/frontend/features/pi/projectThread.ts:15-32` · function · ×2 files · ×2 uses

```ts
export function useProjectThread(modeKind: string): FrontThread | null
```

Null without a project and without a thread. Text for a project without its thread in front goes into a new session.
