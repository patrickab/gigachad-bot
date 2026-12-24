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

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchiveInput`](#interface-ArchiveInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:18` |
| [`MARK_METHODS`](#interface-MARK_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name. | `packages/harness-bridge/src/pi/service/marks.ts:13-16` |
| [`PinInput`](#interface-PinInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:20` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:36` |

<a id="interface-ArchiveInput"></a>

**`ArchiveInput`** · `packages/harness-bridge/src/pi/service/marks.ts:18` · type · ×1 files · ×1 uses

```ts
export type ArchiveInput
```

<a id="interface-MARK_METHODS"></a>

**`MARK_METHODS`** · `packages/harness-bridge/src/pi/service/marks.ts:13-16` · constant · ×1 files · ×2 uses

```ts
export const MARK_METHODS
```

The service methods of the `Engine` operations of the same name.

<a id="interface-PinInput"></a>

**`PinInput`** · `packages/harness-bridge/src/pi/service/marks.ts:20` · type · ×1 files · ×1 uses

```ts
export type PinInput
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/marks.ts:36` · unknown · ×1 files · ×1 uses
