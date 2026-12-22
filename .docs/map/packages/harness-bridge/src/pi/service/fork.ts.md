# `packages/harness-bridge/src/pi/service/fork.ts`

Operation group of `fork` (capability `fork`, contract `pi-session-tree`, "Fork").

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FORK_METHODS`](#interface-FORK_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/fork.ts:30-32` |
| [`ForkInput`](#interface-ForkInput) | type | ×1 | ×1 | Without `checkpoint` the fork is of the whole session. | `packages/harness-bridge/src/pi/service/fork.ts:35` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/fork.ts:45` |

<a id="interface-FORK_METHODS"></a>

**`FORK_METHODS`** · `packages/harness-bridge/src/pi/service/fork.ts:30-32` · constant · ×1 files · ×1 uses

```ts
export const FORK_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-ForkInput"></a>

**`ForkInput`** · `packages/harness-bridge/src/pi/service/fork.ts:35` · type · ×1 files · ×1 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/fork.ts:45` · unknown · ×1 files · ×1 uses
