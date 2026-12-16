# `pi-host/src/supervisor/process-identity.ts`

Who owns a process id, safe against pid reuse: a pid alone says nothing after a restart or reboot.

## Directory

- [`pi-host/src/supervisor/`](../supervisor.md)

## Imported by

- [`pi-host/src/host/local/holders.ts`](../host/local/holders.ts.md)
- [`pi-host/src/supervisor/resume.ts`](resume.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`processStartIdentity`](#interface-processStartIdentity) | function | ×2 | ×4 | Kernel start time of `pid` qualified by the boot id, null when the process is gone or the platform has no `/proc`. | `pi-host/src/supervisor/process-identity.ts:23-35` |
| [`isProcessAlive`](#interface-isProcessAlive) | function | ×1 | ×1 | `pid` names a process that exists (a zombie counts, the identity check tells the owner apart). | `pi-host/src/supervisor/process-identity.ts:11-20` |

<a id="interface-processStartIdentity"></a>

**`processStartIdentity`** · `pi-host/src/supervisor/process-identity.ts:23-35` · function · ×2 files · ×4 uses

```ts
export async function processStartIdentity(pid: number): Promise<string | null>
```

Kernel start time of `pid` qualified by the boot id, null when the process is gone or the platform has no `/proc`.

<a id="interface-isProcessAlive"></a>

**`isProcessAlive`** · `pi-host/src/supervisor/process-identity.ts:11-20` · function · ×1 files · ×1 uses

```ts
export function isProcessAlive(pid: number): boolean
```

`pid` names a process that exists (a zombie counts, the identity check tells the owner apart).
