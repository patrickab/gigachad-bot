# `pi-host/src/supervisor/lock.ts`

The M1 lock a live session holds on its session file, taken and released through the `Host`.

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imports

- [`pi-host/src/host/index.ts`](../host/index.ts.md)

## Imported by

- [`pi-host/src/supervisor/host.ts`](host.ts.md)
- [`pi-host/src/supervisor/session.ts`](session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionLock`](#interface-SessionLock) | class | ×2 | ×2 |  | `pi-host/src/supervisor/lock.ts:11-39` |
| [`TakeOutcome`](#interface-TakeOutcome) | type | ×0 | ×0 |  | `pi-host/src/supervisor/lock.ts:9` |

<a id="interface-SessionLock"></a>

**`SessionLock`** · `pi-host/src/supervisor/lock.ts:11-39` · class · ×2 files · ×2 uses

```ts
export class SessionLock
```

<a id="interface-TakeOutcome"></a>

**`TakeOutcome`** · `pi-host/src/supervisor/lock.ts:9` · type · ×0 files · ×0 uses

```ts
export type TakeOutcome
```
