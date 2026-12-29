# `packages/machine-settings/src/reader.ts`

Reads this machine's settings file and gives every setting its effective value and where it came from.

The file is an optional YAML mapping; a setting it leaves out takes what its declaration says applies without it.

Consumes:
- The entry declarations: the known names, what each accepts, and its value and source without the file
- `GIGACHAD_MACHINE_FILE`, else `gigachad-bot/machine.yaml` under `XDG_CONFIG_HOME` or `~/.config`
- Bun's YAML parser

Provides:
- Effective values and their sources, read anew at every call
- `MachineFileError` with a one-line message naming the file, and the entry if one is at fault

Invariants:
- A file with any unknown entry or unaccepted value is refused whole: no partial settings are returned

Facts:
- A missing or empty file means no settings; any other read error is refused
- An environment variable set to the empty string counts as unset
- There is no cache here: each call reads the file again

## Directory

- [`packages/machine-settings/src/`](../src.md)

## Imports

- [`packages/machine-settings/src/entries.ts`](entries.ts.md)

## Imported by

- [`packages/machine-settings/src/command.ts`](command.ts.md)
- [`packages/machine-settings/src/index.ts`](index.ts.md)
- [`packages/machine-settings/src/scarcity.ts`](scarcity.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MachineFileError`](#interface-MachineFileError) | class | ×2 | ×1 | The message is one line that names the file and, if one is at fault, the entry. | `packages/machine-settings/src/reader.ts:11-13` |
| [`machineSettings`](#interface-machineSettings) | function | ×2 | ×1 |  | `packages/machine-settings/src/reader.ts:17-20` |
| [`effectiveSettings`](#interface-effectiveSettings) | function | ×1 | ×3 |  | `packages/machine-settings/src/reader.ts:27-35` |
| [`machineSettingSources`](#interface-machineSettingSources) | function | ×1 | ×0 |  | `packages/machine-settings/src/reader.ts:22-25` |
| [`EffectiveSetting`](#interface-EffectiveSetting) | type | ×0 | ×0 |  | `packages/machine-settings/src/reader.ts:15` |

<a id="interface-MachineFileError"></a>

**`MachineFileError`** · `packages/machine-settings/src/reader.ts:11-13` · class · ×2 files · ×1 uses

```ts
export class MachineFileError extends Error
```

The message is one line that names the file and, if one is at fault, the entry.

<a id="interface-machineSettings"></a>

**`machineSettings`** · `packages/machine-settings/src/reader.ts:17-20` · function · ×2 files · ×1 uses

```ts
export function machineSettings(): MachineSettings
```

<a id="interface-effectiveSettings"></a>

**`effectiveSettings`** · `packages/machine-settings/src/reader.ts:27-35` · function · ×1 files · ×3 uses

```ts
export function effectiveSettings(): Record<EntryName, EffectiveSetting>
```

<a id="interface-machineSettingSources"></a>

**`machineSettingSources`** · `packages/machine-settings/src/reader.ts:22-25` · function · ×1 files · ×0 uses

```ts
export function machineSettingSources(): Record<EntryName, SettingSource>
```

<a id="interface-EffectiveSetting"></a>

**`EffectiveSetting`** · `packages/machine-settings/src/reader.ts:15` · type · ×0 files · ×0 uses

```ts
export type EffectiveSetting
```
