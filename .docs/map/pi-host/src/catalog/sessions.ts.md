# `pi-host/src/catalog/sessions.ts`

Contract `SessionInfo` (C5): a Host's session metadata plus pin, profile (G5) and live status.

## Directory

- [`pi-host/src/catalog/`](../catalog.md)

## Imports

- [`pi-host/src/catalog/cache.ts`](cache.ts.md)
- [`pi-host/src/host/index.ts`](../host/index.ts.md)
- [`pi-host/src/supervisor/index.ts`](../supervisor/index.ts.md)

## Imported by

- [`pi-host/src/catalog/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionInfo`](#interface-SessionInfo) | type | ×2 | ×2 |  | `pi-host/src/catalog/sessions.ts:11-36` |
| [`sessionInfo`](#interface-sessionInfo) | function | ×2 | ×4 | `SessionInfo` of a session file, undefined when it is missing or not a Pi session. | `pi-host/src/catalog/sessions.ts:65-68` |
| [`listSessions`](#interface-listSessions) | function | ×1 | ×1 | Sessions of `cwd` (every cwd when null), newest first. | `pi-host/src/catalog/sessions.ts:71-73` |

<a id="interface-SessionInfo"></a>

**`SessionInfo`** · `pi-host/src/catalog/sessions.ts:11-36` · type · ×2 files · ×2 uses

```ts
export type SessionInfo
```

<a id="interface-sessionInfo"></a>

**`sessionInfo`** · `pi-host/src/catalog/sessions.ts:65-68` · function · ×2 files · ×4 uses

```ts
export async function sessionInfo(host: Host, sessionPath: string, live: LiveSessions): Promise<SessionInfo | undefined>
```

`SessionInfo` of a session file, undefined when it is missing or not a Pi session.

<a id="interface-listSessions"></a>

**`listSessions`** · `pi-host/src/catalog/sessions.ts:71-73` · function · ×1 files · ×1 uses

```ts
export async function listSessions(host: Host, cwd: string | null, archived: boolean, live: LiveSessions): Promise<SessionInfo[]>
```

Sessions of `cwd` (every cwd when null), newest first.
