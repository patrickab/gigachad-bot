# `src/frontend/features/pi/sessionStore.ts`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/piSocket.ts`](piSocket.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](RepoWiki.tsx.md)
- [`src/frontend/features/pi/notifications.ts`](notifications.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePiRepositories`](#interface-usePiRepositories) | function | ×5 | ×5 | The checkouts under `~/git` (`/api/pi/repos`), read along with the session lists: empty until a `usePiSessions` read… | `src/frontend/features/pi/sessionStore.ts:179-181` |
| [`refreshPiSessions`](#interface-refreshPiSessions) | function | ×3 | ×4 | Read every watched list again, for changes pi-host does not announce with `sessions_changed` (a pin writes no session… | `src/frontend/features/pi/sessionStore.ts:174-176` |
| [`usePiSessions`](#interface-usePiSessions) | function | ×3 | ×3 | Sessions of `profile` (any when omitted), kept live. | `src/frontend/features/pi/sessionStore.ts:162-171` |
| [`markPiSessionRead`](#interface-markPiSessionRead) | function | ×2 | ×3 | Clear the unread mark of `sessionId`, e.g. while it is in view. | `src/frontend/features/pi/sessionStore.ts:199-203` |
| [`usePiSessionStatus`](#interface-usePiSessionStatus) | function | ×2 | ×3 | Live status of `sessionId`, idle and read for null. | `src/frontend/features/pi/sessionStore.ts:253-256` |
| [`PiSessionEvent`](liveSession.ts.md#interface-PiSessionEvent) | re-export | ×1 | ×2 | from src/frontend/features/pi/liveSession.ts | `src/frontend/features/pi/sessionStore.ts:22` |
| [`PiSessionStatus`](#interface-PiSessionStatus) | interface | ×1 | ×2 | Live status of one session for sidebar rows, the picker and tab titles. | `src/frontend/features/pi/sessionStore.ts:25-35` |
| [`PiSessionsProvider`](#interface-PiSessionsProvider) | function | ×1 | ×2 | Mounted once in `AppShell`: follows the run state of every session the page attaches, and unread marks other tabs set. | `src/frontend/features/pi/sessionStore.ts:285-300` |
| [`piSessionEvents`](#interface-piSessionEvents) | constant | ×1 | ×1 | Run events of every session this page attached, for notifications. | `src/frontend/features/pi/sessionStore.ts:311-316` |
| [`searchPiSessions`](#interface-searchPiSessions) | function | ×1 | ×1 | Sessions of every repo (of `profile` when given) whose entries match `query`, none for a blank query. | `src/frontend/features/pi/sessionStore.ts:303-308` |
| [`usePiSessionsSummary`](#interface-usePiSessionsSummary) | function | ×1 | ×1 | `summarize` of the live statuses of `sessionIds`, re-read as any changes: a string, so unchanged summaries stay… | `src/frontend/features/pi/sessionStore.ts:247-250` |
| [`PiSearchHit`](../../lib/backend/api/pi.ts.md#interface-PiSearchHit) | re-export | ×0 | ×0 | from src/frontend/lib/backend/api/pi.ts | `src/frontend/features/pi/sessionStore.ts:22` |
| [`piSessionProfile`](#interface-piSessionProfile) | function | ×0 | ×0 | The profile of `session`: one written before profiles existed is a coding session (G5). | `src/frontend/features/pi/sessionStore.ts:157-159` |

<a id="interface-usePiRepositories"></a>

**`usePiRepositories`** · `src/frontend/features/pi/sessionStore.ts:179-181` · function · ×5 files · ×5 uses

```ts
export function usePiRepositories(): PiRepository[]
```

The checkouts under `~/git` (`/api/pi/repos`), read along with the session lists: empty until a `usePiSessions` read them.

<a id="interface-refreshPiSessions"></a>

**`refreshPiSessions`** · `src/frontend/features/pi/sessionStore.ts:174-176` · function · ×3 files · ×4 uses

```ts
export function refreshPiSessions(): void
```

Read every watched list again, for changes pi-host does not announce with `sessions_changed` (a pin writes no session file).

<a id="interface-usePiSessions"></a>

**`usePiSessions`** · `src/frontend/features/pi/sessionStore.ts:162-171` · function · ×3 files · ×3 uses

```ts
export function usePiSessions(filter: { profile?: PiProfile } = {}): { sessions: PiSessionInfo[]; loading: boolean; error: string | null }
```

Sessions of `profile` (any when omitted), kept live.

<a id="interface-markPiSessionRead"></a>

**`markPiSessionRead`** · `src/frontend/features/pi/sessionStore.ts:199-203` · function · ×2 files · ×3 uses

```ts
export function markPiSessionRead(sessionId: string): void
```

Clear the unread mark of `sessionId`, e.g. while it is in view.

<a id="interface-usePiSessionStatus"></a>

**`usePiSessionStatus`** · `src/frontend/features/pi/sessionStore.ts:253-256` · function · ×2 files · ×3 uses

```ts
export function usePiSessionStatus(sessionId: string | null): PiSessionStatus
```

Live status of `sessionId`, idle and read for null.

<a id="interface-PiSessionEvent"></a>

**`PiSessionEvent`** · `src/frontend/features/pi/sessionStore.ts:22` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md#interface-PiSessionEvent)

<a id="interface-PiSessionStatus"></a>

**`PiSessionStatus`** · `src/frontend/features/pi/sessionStore.ts:25-35` · interface · ×1 files · ×2 uses

```ts
export interface PiSessionStatus
```

Live status of one session for sidebar rows, the picker and tab titles.

<a id="interface-PiSessionsProvider"></a>

**`PiSessionsProvider`** · `src/frontend/features/pi/sessionStore.ts:285-300` · function · ×1 files · ×2 uses

```ts
export function PiSessionsProvider({ children }: { children: ReactNode })
```

Mounted once in `AppShell`: follows the run state of every session the page attaches, and unread marks other tabs set.

<a id="interface-piSessionEvents"></a>

**`piSessionEvents`** · `src/frontend/features/pi/sessionStore.ts:311-316` · constant · ×1 files · ×1 uses

```ts
export const piSessionEvents
```

Run events of every session this page attached, for notifications.

<a id="interface-searchPiSessions"></a>

**`searchPiSessions`** · `src/frontend/features/pi/sessionStore.ts:303-308` · function · ×1 files · ×1 uses

```ts
export async function searchPiSessions(query: string, filter: { profile?: PiProfile } = {}, signal?: AbortSignal): Promise<PiSearchHit[]>
```

Sessions of every repo (of `profile` when given) whose entries match `query`, none for a blank query.

<a id="interface-usePiSessionsSummary"></a>

**`usePiSessionsSummary`** · `src/frontend/features/pi/sessionStore.ts:247-250` · function · ×1 files · ×1 uses

```ts
export function usePiSessionsSummary(sessionIds: readonly string[], summarize: (statuses: PiSessionStatus[]) => string): string
```

`summarize` of the live statuses of `sessionIds`, re-read as any changes: a string, so unchanged summaries stay identical.

<a id="interface-PiSearchHit"></a>

**`PiSearchHit`** · `src/frontend/features/pi/sessionStore.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/backend/api/pi.ts`](../../lib/backend/api/pi.ts.md#interface-PiSearchHit)

<a id="interface-piSessionProfile"></a>

**`piSessionProfile`** · `src/frontend/features/pi/sessionStore.ts:157-159` · function · ×0 files · ×0 uses

```ts
export function piSessionProfile(session: Pick<PiSessionInfo, "profile">): PiProfile
```

The profile of `session`: one written before profiles existed is a coding session (G5).
