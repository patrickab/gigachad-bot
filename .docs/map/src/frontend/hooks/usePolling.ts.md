# `src/frontend/hooks/usePolling.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/editor/diff/useRootDiff.ts`](../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../features/factory/useTaskSession.ts.md)
- [`src/frontend/features/factory/useTaskTimeline.ts`](../features/factory/useTaskTimeline.ts.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/pi/FactoryRelease.tsx`](../features/pi/FactoryRelease.tsx.md)
- [`src/frontend/hooks/useDocumentChat.ts`](useDocumentChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePolling`](#interface-usePolling) | function | ×8 | ×8 | Run `load` at once and then every `intervalMs` while polling, never twice at the same time. | `src/frontend/hooks/usePolling.ts:32-60` |

<a id="interface-usePolling"></a>

**`usePolling`** · `src/frontend/hooks/usePolling.ts:32-60` · function · ×8 files · ×8 uses

```ts
export function usePolling(load: (signal: AbortSignal) => Promise<unknown> | void, { intervalMs, active = true, refreshOnFocus = false, runWhileHidden = false, restartKey }: PollingOptions): void
```

Run `load` at once and then every `intervalMs` while polling, never twice at the same time.

- Each start (activation, `intervalMs` or `restartKey` change, the page showing again) begins with a run and a fresh in-flight guard
- `load` gets a signal that aborts when that polling run stops, so a late result can be dropped
- The latest `load` is always called, so it may be an inline closure
