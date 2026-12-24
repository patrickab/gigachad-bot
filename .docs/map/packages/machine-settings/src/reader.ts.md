# `packages/machine-settings/src/reader.ts`

Reads the machine file and answers every entry's effective value and source.

## Directory

- [`packages/machine-settings/src/`](../src.md)

## Imports

- [`packages/machine-settings/src/entries.ts`](entries.ts.md)

## Imported by

- [`packages/machine-settings/src/command.ts`](command.ts.md)
- [`packages/machine-settings/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MachineFileError`](#interface-MachineFileError) | class | ×2 | ×1 | The machine file is refused; the message is one line that names the file and, if one is at fault, the entry. | `packages/machine-settings/src/reader.ts:13-15` |
| [`effectiveSettings`](#interface-effectiveSettings) | function | ×1 | ×3 | Every entry with its value and source, in the order of their declaration. | `packages/machine-settings/src/reader.ts:30-38` |
| [`machineSettingSources`](#interface-machineSettingSources) | function | ×1 | ×0 |  | `packages/machine-settings/src/reader.ts:24-27` |
| [`machineSettings`](#interface-machineSettings) | function | ×1 | ×0 |  | `packages/machine-settings/src/reader.ts:19-22` |
| [`EffectiveSetting`](#interface-EffectiveSetting) | type | ×0 | ×0 |  | `packages/machine-settings/src/reader.ts:17` |

<a id="interface-MachineFileError"></a>

**`MachineFileError`** · `packages/machine-settings/src/reader.ts:13-15` · class · ×2 files · ×1 uses

```ts
export class MachineFileError extends Error
```

The machine file is refused; the message is one line that names the file and, if one is at fault, the entry.

<a id="interface-effectiveSettings"></a>

**`effectiveSettings`** · `packages/machine-settings/src/reader.ts:30-38` · function · ×1 files · ×3 uses

```ts
export function effectiveSettings(): Record<EntryName, EffectiveSetting>
```

Every entry with its value and source, in the order of their declaration.

<a id="interface-machineSettingSources"></a>

**`machineSettingSources`** · `packages/machine-settings/src/reader.ts:24-27` · function · ×1 files · ×0 uses

```ts
export function machineSettingSources(): Record<EntryName, SettingSource>
```

<a id="interface-machineSettings"></a>

**`machineSettings`** · `packages/machine-settings/src/reader.ts:19-22` · function · ×1 files · ×0 uses

```ts
export function machineSettings(): MachineSettings
```

<a id="interface-EffectiveSetting"></a>

**`EffectiveSetting`** · `packages/machine-settings/src/reader.ts:17` · type · ×0 files · ×0 uses

```ts
export type EffectiveSetting
```
