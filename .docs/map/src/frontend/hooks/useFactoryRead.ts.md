# `src/frontend/hooks/useFactoryRead.ts`

React hook through which a view reads a list of the agent factory and keeps it current while visible

Several views show the same factory lists, and each read costs a call into the factory. The hook lets readers of the same action and parameters share one read, and pauses reading while nobody can see the result.

Consumes:
- The data layer's shared factory reads, which hold the answers and pace the reads
- The page's visibility and whether the app tab is in front

Provides:
- The last good answer, the latest failure's text and an awaitable refresh that never rejects

Invariants:
- A reader counts as visible only when the page, its app tab and its own view all show

Facts:
- Null params read nothing
- A failed read keeps the last answer and sets the error; the next good read clears it
- A notice missed while hidden is read once when the reader shows again
- The params object may be new on every render: readers are matched by content

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/useFactoryTasks.ts`](../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../features/mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/pi/FactoryRelease.tsx`](../features/pi/FactoryRelease.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../features/pi/useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](../features/pi/useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../features/pi/useSessionWaves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryRead`](#interface-useFactoryRead) | function | ×7 | ×9 | The answer of the factory's `action` with `params` (null reads nothing), kept current while the reader is visible: page… | `src/frontend/hooks/useFactoryRead.ts:26-43` |

<a id="interface-useFactoryRead"></a>

**`useFactoryRead`** · `src/frontend/hooks/useFactoryRead.ts:26-43` · function · ×7 files · ×9 uses

```ts
export function useFactoryRead<A extends FactoryReadAction>(
  action: A,
  params: Record<string, unknown> | null,
  { isShown = true, restMs = 0 }: FactoryReadOptions = {},
): { answer: FactoryReadAnswers[A] | undefined; error: string | null; refresh: () => Promise<void> }
```

The answer of the factory's `action` with `params` (null reads nothing), kept current while the reader is visible: page
visible, app tab in front, `isShown`.

- A failed read keeps the last `answer` and sets `error`, the next good one clears it
- `refresh` settles once a read begun after the call ended, and never rejects
