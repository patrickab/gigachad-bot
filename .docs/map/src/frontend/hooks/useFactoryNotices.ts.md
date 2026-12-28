# `src/frontend/hooks/useFactoryNotices.ts`

Re-runs a view's own read when the agent factory reports a change of its topics, only while visible.

Consumes:
- The factory change stream and the paced-run helper

Provides:
- A read on becoming visible, after each notice and on an optional repeat, never two at once

Invariants:
- `read` returns its promise, so the next run waits for it, and handles its own failure

Facts:
- The notice callback returns nothing, so the stream adds no rest of its own
- A read that several views share belongs in `useFactoryRead`, not here

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPage.tsx`](../features/factory/AgentPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../features/factory/useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../features/factory/useTaskTimeline.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RUNNING_FALLBACK_MS`](#interface-RUNNING_FALLBACK_MS) | constant | ×4 | ×4 | The slow repeat of views of running work: a killed runner writes nothing, so no notice tells that its work stopped. | `src/frontend/hooks/useFactoryNotices.ts:10` |
| [`useFactoryNotices`](#interface-useFactoryNotices) | function | ×3 | ×3 | Run `read` once when the reader becomes visible (page visible, app tab or view in front, `isShown`), then after each… | `src/frontend/hooks/useFactoryNotices.ts:28-69` |

<a id="interface-RUNNING_FALLBACK_MS"></a>

**`RUNNING_FALLBACK_MS`** · `src/frontend/hooks/useFactoryNotices.ts:10` · constant · ×4 files · ×4 uses

```ts
export const RUNNING_FALLBACK_MS
```

The slow repeat of views of running work: a killed runner writes nothing, so no notice tells that its work stopped.

<a id="interface-useFactoryNotices"></a>

**`useFactoryNotices`** · `src/frontend/hooks/useFactoryNotices.ts:28-69` · function · ×3 files · ×3 uses

```ts
export function useFactoryNotices(
  read: () => Promise<unknown> | void,
  { topics, isShown = true, fallbackMs = null }: FactoryNoticesOptions,
): void
```

Run `read` once when the reader becomes visible (page visible, app tab or view in front, `isShown`), then after each notice of
its topics or reopened connection, never twice at the same time.

- `read` must return its promise, which the next run waits for, and handle its own failure
- Changed topics cause one run
- `read` may be an inline closure: the latest one is called
