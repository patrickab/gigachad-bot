# `agents/contracts/wave-changelog.ts`

Defines how a wave's orchestrator hands over the reviewed wave's changelog entry and its summary for the user.

Consumes:
- The hand-over contract type

Provides:
- The `wave_changelog` hand-over: the entry, empty when the repository keeps no changelog, and a summary only when asked for

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WAVE_CHANGELOG`](#interface-WAVE_CHANGELOG) | constant | ×1 | ×2 |  | `agents/contracts/wave-changelog.ts:12-16` |
| [`WaveChangelog`](#interface-WaveChangelog) | type | ×1 | ×0 |  | `agents/contracts/wave-changelog.ts:10` |

<a id="interface-WAVE_CHANGELOG"></a>

**`WAVE_CHANGELOG`** · `agents/contracts/wave-changelog.ts:12-16` · constant · ×1 files · ×2 uses

```ts
export const WAVE_CHANGELOG: AgentContract<WaveChangelog>
```

<a id="interface-WaveChangelog"></a>

**`WaveChangelog`** · `agents/contracts/wave-changelog.ts:10` · type · ×1 files · ×0 uses

```ts
export type WaveChangelog
```
