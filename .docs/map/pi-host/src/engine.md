# `pi-host/src/engine`

?

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Threads' grants on agent-factory's tool server (contract thread-supervisor, sections 1 and 3), held through the… |
| [`index.ts`](engine/index.ts.md)                   | Serves harness-bridge's Engine (the t3 engine) to the backend: one HTTP call route, an image route and an event socket. |
| [`roleDefinition.ts`](engine/roleDefinition.ts.md) | Builds `createSession`'s input from a named role file (contract role-files): its agent definition and, without a… |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/gateway/`](gateway.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:74` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:84-100` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×3 | The data of one `/engine/events` socket; `stop` ends its engine iteration. | `pi-host/src/engine/index.ts:80` |
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×1 | ×1 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:36` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 | A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read… | `pi-host/src/engine/index.ts:118-334` |

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:74` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `pi-host/src/engine/index.ts:84-100` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `pi-host/src/engine/index.ts:80` · type · ×1 files · ×3 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `stop` ends its engine iteration.

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:36` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

**`createEngineBridge`** · `pi-host/src/engine/index.ts:118-334` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge(
  connect: () => Promise<Engine> = connectEngine,
  rolesDirectory = ROLES_DIRECTORY,
  pinnedModel: string | undefined = PREVIEW_MODEL,
  factoryGrants: FactoryGrants = createFactoryGrants(),
): EngineBridge
```

A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
from `rolesDirectory`; `pinnedModel` replaces the model of every thread start and model change; `factoryGrants` holds
agent-factory's grants.
