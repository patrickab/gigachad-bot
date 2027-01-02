# `src/frontend/contexts/StartupReadContext.tsx`

Limits how long the app's startup reads may take, retries them, and shows failures in one banner.

Without it a stuck or failed first read would leave part of the workspace empty with no way back except a reload. Each reader registers its load here; failures are collected into a single banner whose retry leaves the workspace mounted.

Consumes:
- The change feed's start position, awaited before each attempt
- The data layer's `loadWithRetries` for the time limit of an attempt, leaving a hanging connection and the delayed retry

Provides:
- A bounded read that hands its value to the caller and answers why it failed, or null
- One banner naming every failed startup read, with a retry for all of them

Invariants:
- The `load` function must be stable: a new identity restarts the read
- A read starts once the change feed holds its head, so every later change arrives as an event; it also starts when the feed's first connection failed or took over five seconds, or without EventSource

State:
- Failures by reader id in the provider; each reader's effect keeps one abort controller, which ends its attempts and waits on cleanup

Facts:
- The time limit (15 s) covers the wait for the change feed too; a timed-out attempt leaves the connection pool before any retry
- The first run retries once by itself after two seconds and only a second failure shows the banner; a retry from the banner makes a single attempt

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
| [`StartupReadProvider`](#interface-StartupReadProvider) | function | ×1 | ×2 |  | `src/frontend/contexts/StartupReadContext.tsx:12-41` |
| [`useStartupRead`](#interface-useStartupRead) | function | ×1 | ×2 | Runs a startup read, once more by itself after a first failure, and answers why it failed. A new `load` starts it… | `src/frontend/contexts/StartupReadContext.tsx:47-87` |

<a id="interface-StartupReadProvider"></a>

**`StartupReadProvider`** · `src/frontend/contexts/StartupReadContext.tsx:12-41` · function · ×1 files · ×2 uses

```tsx
export function StartupReadProvider({ children }: { children: ReactNode })
```

<a id="interface-useStartupRead"></a>

**`useStartupRead`** · `src/frontend/contexts/StartupReadContext.tsx:47-87` · function · ×1 files · ×2 uses

```tsx
export function useStartupRead<T>(label: string, load: (signal: AbortSignal) => Promise<T>, apply: (value: T) => void, enabled = true): string | null
```

Runs a startup read, once more by itself after a first failure, and answers why it failed.
A new `load` starts it again, so keep it stable.
