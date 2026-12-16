# `pi-host/src/supervisor/resume.ts`

Auto-resume of interrupted runs: a small state file per pi-host process lists the sessions with an active run, the next…

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imports

- [`pi-host/src/json.ts`](../json.ts.md)
- [`pi-host/src/supervisor/process-identity.ts`](process-identity.ts.md)
- [`pi-host/src/supervisor/profiles.ts`](profiles.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)
- [`pi-host/src/supervisor/host.ts`](host.ts.md)
- [`pi-host/src/supervisor/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ResumeState`](#interface-ResumeState) | class | ×3 | ×3 |  | `pi-host/src/supervisor/resume.ts:51-185` |
| [`RESUME_PROMPT`](#interface-RESUME_PROMPT) | constant | ×1 | ×1 |  | `pi-host/src/supervisor/resume.ts:25` |
| [`RunRecord`](#interface-RunRecord) | type | ×1 | ×1 |  | `pi-host/src/supervisor/resume.ts:29` |

<a id="interface-ResumeState"></a>

**`ResumeState`** · `pi-host/src/supervisor/resume.ts:51-185` · class · ×3 files · ×3 uses

```ts
export class ResumeState
```

<a id="interface-RESUME_PROMPT"></a>

**`RESUME_PROMPT`** · `pi-host/src/supervisor/resume.ts:25` · constant · ×1 files · ×1 uses

```ts
export const RESUME_PROMPT
```

<a id="interface-RunRecord"></a>

**`RunRecord`** · `pi-host/src/supervisor/resume.ts:29` · type · ×1 files · ×1 uses

```ts
export type RunRecord
```
