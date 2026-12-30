# `agents/contracts/wave-changelog.ts`

Defines what a wave's orchestrator hands over after review: changelog entry, commit message and summary for the user.

Consumes:
- The landing commit shape and the hand-over contract type

Provides:
- The `wave_changelog` hand-over: the entry, empty when the repository keeps no changelog, a summary only when asked for, and the wave's commit message

Facts:
- The schema keeps `commit` optional, but the receiver's check (`checkWaveChangelog`) refuses a hand-over without one

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/commit-message.ts`](commit-message.ts.md)
- [`agents/contracts/contract.ts`](contract.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WAVE_CHANGELOG`](#interface-WAVE_CHANGELOG) | constant | ×1 | ×2 |  | `agents/contracts/wave-changelog.ts:14-18` |
| [`WaveChangelog`](#interface-WaveChangelog) | type | ×1 | ×0 |  | `agents/contracts/wave-changelog.ts:12` |

<a id="interface-WAVE_CHANGELOG"></a>

**`WAVE_CHANGELOG`** · `agents/contracts/wave-changelog.ts:14-18` · constant · ×1 files · ×2 uses

```ts
export const WAVE_CHANGELOG: AgentContract<WaveChangelog>
```

<a id="interface-WaveChangelog"></a>

**`WaveChangelog`** · `agents/contracts/wave-changelog.ts:12` · type · ×1 files · ×0 uses

```ts
export type WaveChangelog
```
