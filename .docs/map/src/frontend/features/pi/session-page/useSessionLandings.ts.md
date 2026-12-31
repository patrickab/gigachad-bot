# `src/frontend/features/pi/session-page/useSessionLandings.ts`

What landed of a session's work, read from the factory.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/hooks/useRefreshed.ts`](../../../hooks/useRefreshed.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FACTORY_REFRESH_MS`](#interface-FACTORY_REFRESH_MS) | constant | ×1 | ×1 | Each read starts a factory process on the host. | `src/frontend/features/pi/session-page/useSessionLandings.ts:9` |
| [`useSessionLandings`](#interface-useSessionLandings) | constant | ×1 | ×1 | The landings under any of the session's `ownIds`, newest first. | `src/frontend/features/pi/session-page/useSessionLandings.ts:12-16` |

<a id="interface-FACTORY_REFRESH_MS"></a>

**`FACTORY_REFRESH_MS`** · `src/frontend/features/pi/session-page/useSessionLandings.ts:9` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_REFRESH_MS
```

Each read starts a factory process on the host.

<a id="interface-useSessionLandings"></a>

**`useSessionLandings`** · `src/frontend/features/pi/session-page/useSessionLandings.ts:12-16` · constant · ×1 files · ×1 uses

```ts
export const useSessionLandings
```

The landings under any of the session's `ownIds`, newest first.
