# `src/frontend/features/pi/useThreadFactory.tsx`

The factory part of a Pi tab's thread (contract thread-tab-parts): the Factory panel for `ThreadView`'s `aside` and the…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](useSessionWaves.ts.md)
- [`src/frontend/features/threads/liveThread.ts`](../threads/liveThread.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadFactory`](#interface-ThreadFactory) | interface | ×1 | ×1 |  | `src/frontend/features/pi/useThreadFactory.tsx:21-28` |
| [`useThreadFactory`](#interface-useThreadFactory) | function | ×1 | ×1 | The Factory panel and top bar fields of thread `threadId`, whose folder is `repo`. | `src/frontend/features/pi/useThreadFactory.tsx:56-99` |
| [`importedPiSessionId`](#interface-importedPiSessionId) | function | ×0 | ×0 | The original Pi session id of a thread imported from a Pi session file, else null. | `src/frontend/features/pi/useThreadFactory.tsx:33-37` |

<a id="interface-ThreadFactory"></a>

**`ThreadFactory`** · `src/frontend/features/pi/useThreadFactory.tsx:21-28` · interface · ×1 files · ×1 uses

```tsx
export interface ThreadFactory
```

<a id="interface-useThreadFactory"></a>

**`useThreadFactory`** · `src/frontend/features/pi/useThreadFactory.tsx:56-99` · function · ×1 files · ×1 uses

```tsx
export function useThreadFactory(threadId: string, repo: string): ThreadFactory
```

The Factory panel and top bar fields of thread `threadId`, whose folder is `repo`.

<a id="interface-importedPiSessionId"></a>

**`importedPiSessionId`** · `src/frontend/features/pi/useThreadFactory.tsx:33-37` · function · ×0 files · ×0 uses

```tsx
export function importedPiSessionId(state: LiveThreadState): string | null
```

The original Pi session id of a thread imported from a Pi session file, else null.
