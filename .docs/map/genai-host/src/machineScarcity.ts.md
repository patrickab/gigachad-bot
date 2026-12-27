# `genai-host/src/machineScarcity.ts`

Says whether this machine is short of CPU or memory, which closes unused thread browsers early.

Consumes:
- The machine settings (`cores`, `appStopBelowMb`), load average and `/proc/meminfo`

Provides:
- The scarcity verdict

Invariants:
- The rule is repeated in `src/lib/previews/app_slots.py` (`_is_scarce`) and both must agree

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
