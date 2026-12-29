# `packages/harness-bridge/src/pi/service/modelRequests.ts`

Operation group of the Pi service that pages through the model requests of a session's current conversation.

Consumes:
- The session's conversation as the service reads it, which includes turns that ran before this service started
- The declared methods and capability `modelRequests`

Provides:
- The `sessions.modelRequests` method, oldest first, paged by the shared page rules

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/modelRequests.ts:16` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/modelRequests.ts:16` · unknown · ×1 files · ×1 uses
