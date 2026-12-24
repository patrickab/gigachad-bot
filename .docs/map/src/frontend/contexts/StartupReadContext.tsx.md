# `src/frontend/contexts/StartupReadContext.tsx`

Limits how long the app's startup reads may take, retries them, and shows failures in one banner.

Without it a stuck or failed first read would leave part of the workspace empty with no way back except a reload. Each reader registers its load here; failures are collected into a single banner whose retry leaves the workspace mounted.

Consumes:
- The change feed's start position, awaited before each read
- The API client's connection pool, which can be abandoned for a fresh one

Provides:
- A bounded read with loading state, error and retry
- One banner naming every failed startup read, with a retry for all of them

Invariants:
- The `load` function must be stable: a new identity restarts the read
- A read starts once the change feed holds its head, so every later change arrives as an event; it also starts when the feed's first connection failed or took over five seconds, or without EventSource

State:
- Failures by reader id in the provider; attempt, timers and auto-retry flag inside each reader's effect

Facts:
- A read times out after 15 seconds and then leaves the connection pool before any retry
- A read that never succeeded retries once by itself after two seconds; only the second failure shows the banner

## Directory

- [`src/frontend/contexts/`](../contexts.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](../app/_components/App.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../hooks/useResource.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StartupReadProvider`](#interface-StartupReadProvider) | function | ×1 | ×2 | Surface failed startup reads without replacing or remounting the workspace. | `src/frontend/contexts/StartupReadContext.tsx:18-47` |
| [`useStartupRead`](#interface-useStartupRead) | function | ×1 | ×1 | Bound one startup read and retry it without resetting its consumer's state. Keep `load` stable. | `src/frontend/contexts/StartupReadContext.tsx:50-121` |

<a id="interface-StartupReadProvider"></a>

**`StartupReadProvider`** · `src/frontend/contexts/StartupReadContext.tsx:18-47` · function · ×1 files · ×2 uses

```tsx
export function StartupReadProvider({ children }: { children: ReactNode })
```

Surface failed startup reads without replacing or remounting the workspace.

<a id="interface-useStartupRead"></a>

**`useStartupRead`** · `src/frontend/contexts/StartupReadContext.tsx:50-121` · function · ×1 files · ×1 uses

```tsx
export function useStartupRead<T>(label: string, load: (signal: AbortSignal) => Promise<T>, apply: (value: T) => void, enabled = true)
```

Bound one startup read and retry it without resetting its consumer's state. Keep `load` stable.
