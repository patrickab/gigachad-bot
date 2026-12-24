# `genai-host/src/engine/ownThreads.ts`

Own threads (contract own-threads): a preview's genai-host shares the machine's Pi engine, so its thread ids are the…

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createOwnThreadsGuard`](#interface-createOwnThreadsGuard) | function | ×1 | ×1 |  | `genai-host/src/engine/ownThreads.ts:42-89` |
| [`GuardedCall`](#interface-GuardedCall) | type | ×0 | ×0 |  | `genai-host/src/engine/ownThreads.ts:31-37` |
| [`OwnThreadsGuard`](#interface-OwnThreadsGuard) | type | ×0 | ×0 | Runs a call that may go through and records the threads it creates or deletes; refuses a change to a foreign thread. | `genai-host/src/engine/ownThreads.ts:40` |

<a id="interface-createOwnThreadsGuard"></a>

**`createOwnThreadsGuard`** · `genai-host/src/engine/ownThreads.ts:42-89` · function · ×1 files · ×1 uses

```ts
export function createOwnThreadsGuard(path: string): OwnThreadsGuard
```

<a id="interface-GuardedCall"></a>

**`GuardedCall`** · `genai-host/src/engine/ownThreads.ts:31-37` · type · ×0 files · ×0 uses

```ts
export type GuardedCall
```

<a id="interface-OwnThreadsGuard"></a>

**`OwnThreadsGuard`** · `genai-host/src/engine/ownThreads.ts:40` · type · ×0 files · ×0 uses

```ts
export type OwnThreadsGuard
```

Runs a call that may go through and records the threads it creates or deletes; refuses a change to a foreign thread.
