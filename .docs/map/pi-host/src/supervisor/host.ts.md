# `pi-host/src/supervisor/host.ts`

The supervisor behind `createSupervisor()`: live session registry, `POST /sessions`, `/ws` multiplexing, eviction, and…

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imports

- [`pi-host/src/catalog/entries.ts`](../catalog/entries.ts.md)
- [`pi-host/src/catalog/index.ts`](../catalog/index.ts.md)
- [`pi-host/src/host/index.ts`](../host/index.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)
- [`pi-host/src/media.ts`](../media.ts.md)
- [`pi-host/src/routes.ts`](../routes.ts.md)
- [`pi-host/src/sidecar.ts`](../sidecar.ts.md)
- [`pi-host/src/supervisor/config.ts`](config.ts.md)
- [`pi-host/src/supervisor/index.ts`](index.ts.md)
- [`pi-host/src/supervisor/lock.ts`](lock.ts.md)
- [`pi-host/src/supervisor/profiles.ts`](profiles.ts.md)
- [`pi-host/src/supervisor/resume.ts`](resume.ts.md)
- [`pi-host/src/supervisor/session.ts`](session.ts.md)
- [`pi-host/src/supervisor/spares.ts`](spares.ts.md)

## Imported by

- [`pi-host/src/supervisor/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ResumeOutcome`](#interface-ResumeOutcome) | type | ×1 | ×1 | What happened to one interrupted session at start: `resumed`, or why not (`open`, `locked`, `not_found`, ...). | `pi-host/src/supervisor/host.ts:58` |
| [`SupervisorHost`](#interface-SupervisorHost) | class | ×1 | ×1 |  | `pi-host/src/supervisor/host.ts:119-675` |

<a id="interface-ResumeOutcome"></a>

**`ResumeOutcome`** · `pi-host/src/supervisor/host.ts:58` · type · ×1 files · ×1 uses

```ts
export type ResumeOutcome
```

What happened to one interrupted session at start: `resumed`, or why not (`open`, `locked`, `not_found`, ...).

<a id="interface-SupervisorHost"></a>

**`SupervisorHost`** · `pi-host/src/supervisor/host.ts:119-675` · class · ×1 files · ×1 uses

```ts
export class SupervisorHost implements Supervisor
```
