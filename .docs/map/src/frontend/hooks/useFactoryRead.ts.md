# `src/frontend/hooks/useFactoryRead.ts`

React hook through which a view reads a list of the agent factory and keeps it current while visible

Several views show the same factory lists, and each read costs a call into the factory. A view hands the hook the read declared for it; readers of the same action and parameters share one read, and reading pauses while nobody can see the result.

Consumes:
- The data layer's shared factory reads, which hold the answers and pace the reads
- A view's declared read from the data layer's table of factory views, with its rest after a notice
- The page's visibility and whether the app tab is in front

Provides:
- The last good answer, the latest failure's text and code, and an awaitable refresh that never rejects
- A view can call a held answer urgent, which drops the declared rest so every notice reads again

Invariants:
- A reader counts as visible only when the page, its app tab and its own view all show

Facts:
- A null read reads nothing
- A failed read keeps the last answer and sets the error; the next good read clears it
- A notice missed while hidden is read once when the reader shows again
- The declared read may be a new object on every render: readers are matched by action and parameters

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../features/factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/factory/panel/useFastLaneTasks.ts`](../features/factory/panel/useFastLaneTasks.ts.md)
- [`src/frontend/features/factory/panel/useSessionWaves.ts`](../features/factory/panel/useSessionWaves.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/threads/ThreadAgents.tsx`](../features/threads/ThreadAgents.tsx.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../features/threads/useSupervisedWork.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryRead`](#interface-useFactoryRead) | function | ×7 | ×11 | The answer of a view's declared read (null reads nothing), kept current while the page, the app tab and the view itself… | `src/frontend/hooks/useFactoryRead.ts:25-43` |

<a id="interface-useFactoryRead"></a>

**`useFactoryRead`** · `src/frontend/hooks/useFactoryRead.ts:25-43` · function · ×7 files · ×11 uses

```ts
export function useFactoryRead<A extends FactoryReadAction>(
  declared: FactoryViewRead<A> | null,
  { isShown = true, isUrgent }: FactoryReadOptions<FactoryReadAnswers[A]> = {},
): { answer: FactoryReadAnswers[A] | undefined; error: string | null; errorCode: string | null; refresh: () => Promise<void> }
```

The answer of a view's declared read (null reads nothing), kept current while the page, the app tab and the view itself show.
A failed read keeps the last `answer` and sets `error`, with the factory's own word for it in `errorCode`. `refresh` never rejects.
