# `src/frontend/features/pi/usePiRestart.ts`

Restart Pi: stop the session's Pi child and open the same session again in the same view, so it runs on a fresh child…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePiRestart`](#interface-usePiRestart) | function | ×1 | ×1 | The session's restart, bound to Alt+R while `active` (outside a terminal); a view without `reopen` has none. | `src/frontend/features/pi/usePiRestart.ts:28-61` |
| [`RESTART_WAITS_FOR_TURN`](#interface-RESTART_WAITS_FOR_TURN) | constant | ×0 | ×0 |  | `src/frontend/features/pi/usePiRestart.ts:15` |

<a id="interface-usePiRestart"></a>

**`usePiRestart`** · `src/frontend/features/pi/usePiRestart.ts:28-61` · function · ×1 files · ×1 uses

```ts
export function usePiRestart({ sessionId, reopen, running, notify, active }: {
  sessionId: string
  /** Opens the session again after the close, which starts its new child. */
  reopen: (() => Promise<unknown>) | undefined
  running: boolean
  notify: (text: string, tone: Notice["tone"]) => void
  active: boolean
}): { restart: () => Promise<void>; restarting: boolean }
```

The session's restart, bound to Alt+R while `active` (outside a terminal); a view without `reopen` has none.

`restarting` holds from the close until the view attaches again, so the child's exit in between need not show.

<a id="interface-RESTART_WAITS_FOR_TURN"></a>

**`RESTART_WAITS_FOR_TURN`** · `src/frontend/features/pi/usePiRestart.ts:15` · constant · ×0 files · ×0 uses

```ts
export const RESTART_WAITS_FOR_TURN
```
