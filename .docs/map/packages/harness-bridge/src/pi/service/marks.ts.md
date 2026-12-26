# `packages/harness-bridge/src/pi/service/marks.ts`

Archives and pins sessions, or takes the mark off again.

Consumes:
- The marks store in the service's state directory

Provides:
- Stored archive and pin marks, each change announced with the session's new summary

Facts:
- No writer lock is taken, because marks never touch the session file: a running turn or a terminal Pi neither delays nor refuses them

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/marks.ts`](../marks.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:26` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/marks.ts:26` · unknown · ×1 files · ×1 uses
