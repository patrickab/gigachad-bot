# `packages/machine-settings/src/scarcity.ts`

The one rule for when this machine is scarce of CPU or memory, so that unused things get ended.

Consumes:
- The `cores` and `appStopBelowMb` settings, the load average and `/proc/meminfo`

Provides:
- Scarce when load exceeds `cores` or available memory is below `appStopBelowMb`; unknown memory never counts as scarce
- genai-host imports it, and `src/lib/previews/app_slots.py` asks it through the `scarce` command

## Directory

- [`packages/machine-settings/src/`](../src.md)

## Imports

- [`packages/machine-settings/src/reader.ts`](reader.ts.md)

## Imported by

- [`packages/machine-settings/src/command.ts`](command.ts.md)
- [`packages/machine-settings/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isMachineScarce`](#interface-isMachineScarce) | function | ×2 | ×1 | Load above `cores` or available memory below `appStopBelowMb`; throws `MachineFileError` for a refused machine file. | `packages/machine-settings/src/scarcity.ts:9-12` |
| [`MachineLoad`](#interface-MachineLoad) | type | ×0 | ×0 |  | `packages/machine-settings/src/scarcity.ts:6` |
| [`availableMemoryMb`](#interface-availableMemoryMb) | function | ×0 | ×0 | `Infinity` when `/proc/meminfo`'s text does not tell, so that unknown memory never counts as scarce. | `packages/machine-settings/src/scarcity.ts:15-18` |

<a id="interface-isMachineScarce"></a>

**`isMachineScarce`** · `packages/machine-settings/src/scarcity.ts:9-12` · function · ×2 files · ×1 uses

```ts
export function isMachineScarce({ load, availableMb }: MachineLoad = readLoad()): boolean
```

Load above `cores` or available memory below `appStopBelowMb`; throws `MachineFileError` for a refused machine file.

<a id="interface-MachineLoad"></a>

**`MachineLoad`** · `packages/machine-settings/src/scarcity.ts:6` · type · ×0 files · ×0 uses

```ts
export type MachineLoad
```

<a id="interface-availableMemoryMb"></a>

**`availableMemoryMb`** · `packages/machine-settings/src/scarcity.ts:15-18` · function · ×0 files · ×0 uses

```ts
export function availableMemoryMb(meminfo: string): number
```

`Infinity` when `/proc/meminfo`'s text does not tell, so that unknown memory never counts as scarce.
