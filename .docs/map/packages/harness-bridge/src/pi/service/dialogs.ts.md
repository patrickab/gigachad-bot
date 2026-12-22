# `packages/harness-bridge/src/pi/service/dialogs.ts`

Operation group of Pi's extension UI: the dialogs an extension asks as `DialogRequest`s and their answers (capability…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DIALOG_METHODS`](#interface-DIALOG_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`. | `packages/harness-bridge/src/pi/service/dialogs.ts:42-45` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/dialogs.ts:82` |

<a id="interface-DIALOG_METHODS"></a>

**`DIALOG_METHODS`** · `packages/harness-bridge/src/pi/service/dialogs.ts:42-45` · constant · ×1 files · ×2 uses

```ts
export const DIALOG_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/dialogs.ts:82` · unknown · ×1 files · ×1 uses
