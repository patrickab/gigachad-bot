# `src/frontend/features/pi/factory/ThreadAnalytics.tsx`

Gives the factory's analytics page the waves of one thread to pick from.

Consumes:
- The thread's factory work and the shared wave analytics

Provides:
- The analytics view; without a thread it offers no waves

## Directory

- [`src/frontend/features/pi/factory/`](../factory.md)

## Imports

- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](../../factory/panel/WaveAnalytics.tsx.md)
- [`src/frontend/features/pi/useThreadWork.ts`](../useThreadWork.ts.md)

## Imported by

- [`src/frontend/features/pi/factory/FactoryCompanion.tsx`](FactoryCompanion.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadAnalytics`](#interface-ThreadAnalytics) | function | ×0 | ×0 |  | `src/frontend/features/pi/factory/ThreadAnalytics.tsx:12-14` |

<a id="interface-ThreadAnalytics"></a>

**`ThreadAnalytics`** · `src/frontend/features/pi/factory/ThreadAnalytics.tsx:12-14` · function · ×0 files · ×0 uses

```tsx
export function ThreadAnalytics({ threadId }: { threadId: string | null })
```
