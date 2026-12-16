# `pi-host/src/supervisor/spares.ts`

Spare `coding` children: one started child per directory with a recent user session, handed to the next new session…

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imports

- [`pi-host/src/host/index.ts`](../host/index.ts.md)
- [`pi-host/src/sidecar.ts`](../sidecar.ts.md)
- [`pi-host/src/supervisor/session.ts`](session.ts.md)

## Imported by

- [`pi-host/src/supervisor/host.ts`](host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Spares`](#interface-Spares) | class | ×1 | ×2 |  | `pi-host/src/supervisor/spares.ts:33-161` |
| [`LaunchSpare`](#interface-LaunchSpare) | type | ×0 | ×0 | Start a spare child in `cwd`, undefined when its launch failed. | `pi-host/src/supervisor/spares.ts:31` |
| [`SPARE_SYNC_INTERVAL_MS`](#interface-SPARE_SYNC_INTERVAL_MS) | constant | ×0 | ×0 |  | `pi-host/src/supervisor/spares.ts:20` |
| [`SPARE_WINDOW_MS`](#interface-SPARE_WINDOW_MS) | constant | ×0 | ×0 | A directory keeps its spare while one of its user sessions changed within this window. | `pi-host/src/supervisor/spares.ts:19` |

<a id="interface-Spares"></a>

**`Spares`** · `pi-host/src/supervisor/spares.ts:33-161` · class · ×1 files · ×2 uses

```ts
export class Spares
```

<a id="interface-LaunchSpare"></a>

**`LaunchSpare`** · `pi-host/src/supervisor/spares.ts:31` · type · ×0 files · ×0 uses

```ts
export type LaunchSpare
```

Start a spare child in `cwd`, undefined when its launch failed.

<a id="interface-SPARE_SYNC_INTERVAL_MS"></a>

**`SPARE_SYNC_INTERVAL_MS`** · `pi-host/src/supervisor/spares.ts:20` · constant · ×0 files · ×0 uses

```ts
export const SPARE_SYNC_INTERVAL_MS
```

<a id="interface-SPARE_WINDOW_MS"></a>

**`SPARE_WINDOW_MS`** · `pi-host/src/supervisor/spares.ts:19` · constant · ×0 files · ×0 uses

```ts
export const SPARE_WINDOW_MS
```

A directory keeps its spare while one of its user sessions changed within this window.
