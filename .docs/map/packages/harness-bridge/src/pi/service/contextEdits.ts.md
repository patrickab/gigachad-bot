# `packages/harness-bridge/src/pi/service/contextEdits.ts`

Declares that Pi sessions report folded and pruned context as transcript items.

Folds and prunes are records the pi-context-prune extension leaves in a session. This module holds no logic: it only makes the engine announce the two abilities, while the shared transcript mapping turns the records into items.

Consumes:
- The transcript mapping that turns fold and prune records into items, both from the file and live

Provides:
- The context fold and context prune capabilities of the plain Pi harness

Facts:
- It registers no service method on purpose: no engine operation belongs to these capabilities
- A record that does not resolve gives no item, live as well as stored

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/contextEdits.ts:14` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/contextEdits.ts:14` · unknown · ×1 files · ×1 uses
