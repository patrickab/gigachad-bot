# `pi-host/src/engine/threadSetup.ts`

Thread setup refresh: before an engine call that can start a role thread's agent process, the thread's stored agent…

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/engine/forkDefinition.ts`](forkDefinition.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSetup`](#interface-ThreadSetup) | type | ×1 | ×1 |  | `pi-host/src/engine/threadSetup.ts:44-47` |
| [`createThreadSetup`](#interface-createThreadSetup) | function | ×1 | ×1 |  | `pi-host/src/engine/threadSetup.ts:52-79` |
| [`ThreadSetupOptions`](#interface-ThreadSetupOptions) | type | ×0 | ×0 |  | `pi-host/src/engine/threadSetup.ts:35-42` |

<a id="interface-ThreadSetup"></a>

**`ThreadSetup`** · `pi-host/src/engine/threadSetup.ts:44-47` · type · ×1 files · ×1 uses

```ts
export type ThreadSetup
```

<a id="interface-createThreadSetup"></a>

**`createThreadSetup`** · `pi-host/src/engine/threadSetup.ts:52-79` · function · ×1 files · ×1 uses

```ts
export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup
```

<a id="interface-ThreadSetupOptions"></a>

**`ThreadSetupOptions`** · `pi-host/src/engine/threadSetup.ts:35-42` · type · ×0 files · ×0 uses

```ts
export type ThreadSetupOptions
```
