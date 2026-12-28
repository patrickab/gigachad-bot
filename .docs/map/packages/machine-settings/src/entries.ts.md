# `packages/machine-settings/src/entries.ts`

Declares every setting of the machine file: what it accepts and its value when the file leaves it out.

Consumes:
- The host's name, CPU count and memory

Provides:
- The one declaration of entries, defaults and rules

Invariants:
- A new entry needs a value without the file, and an attribute in `src/lib/foundation/machine_settings.py`

Facts:
- `cores` comes from `cpus()`, because other counts shrink with the reading process's CPU quota or affinity

## Directory

- [`packages/machine-settings/src/`](../src.md)

## Imported by

- [`packages/machine-settings/src/command.ts`](command.ts.md)
- [`packages/machine-settings/src/index.ts`](index.ts.md)
- [`packages/machine-settings/src/reader.ts`](reader.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ENTRY_NAMES`](#interface-ENTRY_NAMES) | constant | ×2 | ×4 |  | `packages/machine-settings/src/entries.ts:86` |
| [`MachineSettings`](#interface-MachineSettings) | type | ×2 | ×4 |  | `packages/machine-settings/src/entries.ts:84` |
| [`SettingSource`](#interface-SettingSource) | type | ×2 | ×2 |  | `packages/machine-settings/src/entries.ts:4` |
| [`isEntryName`](#interface-isEntryName) | constant | ×2 | ×2 |  | `packages/machine-settings/src/entries.ts:88` |
| [`ENTRIES`](#interface-ENTRIES) | constant | ×1 | ×2 |  | `packages/machine-settings/src/entries.ts:63-78` |
| [`EntryName`](#interface-EntryName) | type | ×1 | ×6 |  | `packages/machine-settings/src/entries.ts:82` |
| [`agentSlotsByMemory`](#interface-agentSlotsByMemory) | function | ×0 | ×0 |  | `packages/machine-settings/src/entries.ts:57-61` |

<a id="interface-ENTRY_NAMES"></a>

**`ENTRY_NAMES`** · `packages/machine-settings/src/entries.ts:86` · constant · ×2 files · ×4 uses

```ts
export const ENTRY_NAMES
```

<a id="interface-MachineSettings"></a>

**`MachineSettings`** · `packages/machine-settings/src/entries.ts:84` · type · ×2 files · ×4 uses

```ts
export type MachineSettings
```

<a id="interface-SettingSource"></a>

**`SettingSource`** · `packages/machine-settings/src/entries.ts:4` · type · ×2 files · ×2 uses

```ts
export type SettingSource
```

<a id="interface-isEntryName"></a>

**`isEntryName`** · `packages/machine-settings/src/entries.ts:88` · constant · ×2 files · ×2 uses

```ts
export const isEntryName
```

<a id="interface-ENTRIES"></a>

**`ENTRIES`** · `packages/machine-settings/src/entries.ts:63-78` · constant · ×1 files · ×2 uses

```ts
export const ENTRIES
```

<a id="interface-EntryName"></a>

**`EntryName`** · `packages/machine-settings/src/entries.ts:82` · type · ×1 files · ×6 uses

```ts
export type EntryName
```

<a id="interface-agentSlotsByMemory"></a>

**`agentSlotsByMemory`** · `packages/machine-settings/src/entries.ts:57-61` · function · ×0 files · ×0 uses

```ts
export function agentSlotsByMemory(memoryBytes: number): number
```
