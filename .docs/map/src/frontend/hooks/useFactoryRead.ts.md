# `src/frontend/hooks/useFactoryRead.ts`

Binds a component to a shared factory read (contract factory-read-client): the one way a view reads a factory list.

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/useFactoryTasks.ts`](../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/pi/FactoryRelease.tsx`](../features/pi/FactoryRelease.tsx.md)
- [`src/frontend/features/pi/useBrainstorm.ts`](../features/pi/useBrainstorm.ts.md)
- [`src/frontend/features/pi/useFastLaneTasks.ts`](../features/pi/useFastLaneTasks.ts.md)
- [`src/frontend/features/pi/useSessionWaves.ts`](../features/pi/useSessionWaves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFactoryRead`](#interface-useFactoryRead) | function | ×5 | ×6 | The answer of the factory's `action` with `params` (null reads nothing), kept current while the reader is visible: page… | `src/frontend/hooks/useFactoryRead.ts:26-43` |

<a id="interface-useFactoryRead"></a>

**`useFactoryRead`** · `src/frontend/hooks/useFactoryRead.ts:26-43` · function · ×5 files · ×6 uses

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
