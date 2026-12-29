# `packages/machine-settings/src/index.ts`

Public import of the machine settings: their values and sources, the refused-file error and the scarcity check.
Entry: TypeScript import of this machine's settings

Consumes:
- The reader of the machine file, the entry types and the scarcity rule of this package

Provides:
- What code outside the package gets when it imports `machine-settings`

## Directory

- [`packages/machine-settings/src/`](../src.md)

## Imports

- [`packages/machine-settings/src/entries.ts`](entries.ts.md)
- [`packages/machine-settings/src/reader.ts`](reader.ts.md)
- [`packages/machine-settings/src/scarcity.ts`](scarcity.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MachineFileError`](reader.ts.md#interface-MachineFileError) | re-export | ×0 | ×0 | from packages/machine-settings/src/reader.ts | `packages/machine-settings/src/index.ts:3` |
| [`MachineSettings`](entries.ts.md#interface-MachineSettings) | re-export | ×0 | ×0 | from packages/machine-settings/src/entries.ts | `packages/machine-settings/src/index.ts:2` |
| [`SettingSource`](entries.ts.md#interface-SettingSource) | re-export | ×0 | ×0 | from packages/machine-settings/src/entries.ts | `packages/machine-settings/src/index.ts:2` |
| [`isMachineScarce`](scarcity.ts.md#interface-isMachineScarce) | re-export | ×0 | ×0 | from packages/machine-settings/src/scarcity.ts | `packages/machine-settings/src/index.ts:4` |
| [`machineSettingSources`](reader.ts.md#interface-machineSettingSources) | re-export | ×0 | ×0 | from packages/machine-settings/src/reader.ts | `packages/machine-settings/src/index.ts:3` |
| [`machineSettings`](reader.ts.md#interface-machineSettings) | re-export | ×0 | ×0 | from packages/machine-settings/src/reader.ts | `packages/machine-settings/src/index.ts:3` |

<a id="interface-MachineFileError"></a>

**`MachineFileError`** · `packages/machine-settings/src/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/machine-settings/src/reader.ts`](reader.ts.md#interface-MachineFileError)

<a id="interface-MachineSettings"></a>

**`MachineSettings`** · `packages/machine-settings/src/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/machine-settings/src/entries.ts`](entries.ts.md#interface-MachineSettings)

<a id="interface-SettingSource"></a>

**`SettingSource`** · `packages/machine-settings/src/index.ts:2` · re-export · ×0 files · ×0 uses

Defined in [`packages/machine-settings/src/entries.ts`](entries.ts.md#interface-SettingSource)

<a id="interface-isMachineScarce"></a>

**`isMachineScarce`** · `packages/machine-settings/src/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`packages/machine-settings/src/scarcity.ts`](scarcity.ts.md#interface-isMachineScarce)

<a id="interface-machineSettingSources"></a>

**`machineSettingSources`** · `packages/machine-settings/src/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/machine-settings/src/reader.ts`](reader.ts.md#interface-machineSettingSources)

<a id="interface-machineSettings"></a>

**`machineSettings`** · `packages/machine-settings/src/index.ts:3` · re-export · ×0 files · ×0 uses

Defined in [`packages/machine-settings/src/reader.ts`](reader.ts.md#interface-machineSettings)
