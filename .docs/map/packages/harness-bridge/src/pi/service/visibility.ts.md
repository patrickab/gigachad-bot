# `packages/harness-bridge/src/pi/service/visibility.ts`

Offers the Pi service's method that changes whether an existing session is listed or hidden.

Consumes:
- The marks, which hold a session's visibility and announce the change

Provides:
- The `setVisibility` service method; creating, forking and listing with a visibility go through the ordinary session and fork methods

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/marks.ts`](marks.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/visibility.ts:15` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/visibility.ts:15` · unknown · ×1 files · ×1 uses
