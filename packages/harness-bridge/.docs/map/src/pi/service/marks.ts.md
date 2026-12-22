# `src/pi/service/marks.ts`

Operation group for archive and pin: stores the mark in stateDir and announces the session.

Refuses an unknown session not_found, then writes through marks.ts and announces session.updated. Takes no writer lock, since marks never touch a session file.

Consumes:
- marks.ts markSession
- Sessions.sessionOnDisk, announce

Provides:
- service methods sessions.archive, sessions.pin; capabilities archive, pin

Invariants:
- marks are never written into a session file, so a running turn or a terminal Pi neither delays nor refuses them

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/marks.ts`](../marks.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchiveInput`](#interface-ArchiveInput) | type | ×1 | ×1 |  | `src/pi/service/marks.ts:18` |
| [`MARK_METHODS`](#interface-MARK_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name. | `src/pi/service/marks.ts:13-16` |
| [`PinInput`](#interface-PinInput) | type | ×1 | ×1 |  | `src/pi/service/marks.ts:20` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/marks.ts:36` |

<a id="interface-ArchiveInput"></a>

**`ArchiveInput`** · `src/pi/service/marks.ts:18` · type · ×1 files · ×1 uses

```ts
export type ArchiveInput
```

<a id="interface-MARK_METHODS"></a>

**`MARK_METHODS`** · `src/pi/service/marks.ts:13-16` · constant · ×1 files · ×2 uses

```ts
export const MARK_METHODS
```

The service methods of the `Engine` operations of the same name.

<a id="interface-PinInput"></a>

**`PinInput`** · `src/pi/service/marks.ts:20` · type · ×1 files · ×1 uses

```ts
export type PinInput
```

<a id="interface-default"></a>

**`default`** · `src/pi/service/marks.ts:36` · unknown · ×1 files · ×1 uses
