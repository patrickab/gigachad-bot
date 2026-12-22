# `pi-host/src/engine/threadSetup.ts`

Turn-start refresh: re-resolves a role thread's place before each turn and applies it when its config version changed.

Makes an existing thread follow committed changes of its place files, role file and backend record from its next turn on, without touching a running turn. Never rejects: a failure leaves the thread as it is and puts one notice on it. Also holds the store of each thread's last applied config version.

Consumes:
- the backend's thread records (ThreadRecords: GET/POST /api/internal/tools/threads/{id}/config via tools/backend.ts)
- tool server's bound-token state file (token, session, role, tools): adoption role and the gigachad grant's tools
- resolveThreadPlace and placeSetup (roleDefinition.ts)
- fork's stored definition (forkDefinition.ts), factory grants (factoryGrants.ts)

Provides:
- createThreadSetup(options).refresh(engine, session)
- configVersionStore(statePath?): get/set/delete of a thread's config version
- ThreadRecords and ConfigVersions types

Invariants:
- No record: adopted only with a bound gigachad token (token role, deviations {harness, model, thinking} of the session now; a 409 rereads); no record and no token = untouched
- A running thread (getSession status running) is skipped
- Same version as stored: nothing else happens (no definition write, no setModel)
- Changed version: definition and model applied only when the resolved harness is the thread's; the version is stored either way
- Grants are re-issued only when the place's tool set differs from the thread's grant; an unchanged definition writes nothing
- setModel only when model (pin applied) or a resolved thinking differs from the session's
- A failure stores no version; refreshes of one thread run in sequence

State:
- thread-config-versions.json beside tool-server.json (path from server.ts): {session: version}, read on first use, rewritten whole after each change; in memory without a path

Facts:
- Triggered for send, runCommand and commands only (PROCESS_STARTING_METHODS in index.ts)

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/engine/forkDefinition.ts`](forkDefinition.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/server.ts`](../server.ts.md)
- [`pi-host/src/tools/backend.ts`](../tools/backend.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadRecords`](#interface-ThreadRecords) | type | ×2 | ×2 | The backend's thread records (contract thread-config, internal routes). | `pi-host/src/engine/threadSetup.ts:42-47` |
| [`configVersionStore`](#interface-configVersionStore) | function | ×2 | ×2 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `pi-host/src/engine/threadSetup.ts:220-240` |
| [`ConfigVersions`](#interface-ConfigVersions) | type | ×1 | ×1 | The config version each thread last applied. | `pi-host/src/engine/threadSetup.ts:50-54` |
| [`ThreadSetup`](#interface-ThreadSetup) | type | ×1 | ×1 |  | `pi-host/src/engine/threadSetup.ts:69-72` |
| [`createThreadSetup`](#interface-createThreadSetup) | function | ×1 | ×1 |  | `pi-host/src/engine/threadSetup.ts:85-112` |
| [`ThreadSetupOptions`](#interface-ThreadSetupOptions) | type | ×0 | ×0 |  | `pi-host/src/engine/threadSetup.ts:56-67` |

<a id="interface-ThreadRecords"></a>

**`ThreadRecords`** · `pi-host/src/engine/threadSetup.ts:42-47` · type · ×2 files · ×2 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

<a id="interface-configVersionStore"></a>

**`configVersionStore`** · `pi-host/src/engine/threadSetup.ts:220-240` · function · ×2 files · ×2 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

<a id="interface-ConfigVersions"></a>

**`ConfigVersions`** · `pi-host/src/engine/threadSetup.ts:50-54` · type · ×1 files · ×1 uses

```ts
export type ConfigVersions
```

The config version each thread last applied.

<a id="interface-ThreadSetup"></a>

**`ThreadSetup`** · `pi-host/src/engine/threadSetup.ts:69-72` · type · ×1 files · ×1 uses

```ts
export type ThreadSetup
```

<a id="interface-createThreadSetup"></a>

**`createThreadSetup`** · `pi-host/src/engine/threadSetup.ts:85-112` · function · ×1 files · ×1 uses

```ts
export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup
```

<a id="interface-ThreadSetupOptions"></a>

**`ThreadSetupOptions`** · `pi-host/src/engine/threadSetup.ts:56-67` · type · ×0 files · ×0 uses

```ts
export type ThreadSetupOptions
```
