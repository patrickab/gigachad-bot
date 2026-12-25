# `genai-host/src/machineScarcity.ts`

Whether this machine is scarce of CPU or memory, which ends what nobody uses early (thread browsers). The rule is the…

## Directory

- [`genai-host/src/`](../src.md)

## Imported by

- [`genai-host/src/tools/browserSessions.ts`](tools/browserSessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isMachineScarce`](#interface-isMachineScarce) | function | ×1 | ×1 | Throws `MachineFileError` on an invalid machine file. | `genai-host/src/machineScarcity.ts:13-16` |
| [`MachineLoad`](#interface-MachineLoad) | type | ×0 | ×0 |  | `genai-host/src/machineScarcity.ts:10` |

<a id="interface-isMachineScarce"></a>

**`isMachineScarce`** · `genai-host/src/machineScarcity.ts:13-16` · function · ×1 files · ×1 uses

```ts
export function isMachineScarce({ load, availableMb }: MachineLoad = readLoad()): boolean
```

Throws `MachineFileError` on an invalid machine file.

<a id="interface-MachineLoad"></a>

**`MachineLoad`** · `genai-host/src/machineScarcity.ts:10` · type · ×0 files · ×0 uses

```ts
export type MachineLoad
```
