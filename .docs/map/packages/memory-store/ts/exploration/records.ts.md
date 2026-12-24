# `packages/memory-store/ts/exploration/records.ts`

Defines what an exploration and a finding consist of, and the rules a finding and its verdict must keep.

An exploration is one search for problems in a repository, a finding one problem in it, proposed by a finder and settled by a judge. The field descriptions double as the instructions agents read in the generated tool.

Consumes:
- The log primitive's contract: it runs `validate` on a write and refuses a missing required field itself, while a blank one passes it

Provides:
- The kinds, ranks and statuses of findings, with ranks in the order the report uses
- Refusals with code `invalid` that name the field and the broken rule

Invariants:
- Rules for all write paths belong in `validate`, not in a role's schema: a direct write to the log passes no schema
- A status change brings its own reason and cannot go back to proposed
- A duplicate names another finding of the exploration, which is not itself a duplicate when the link is set
- A boundary is allowed for kind `structure` alone and names at least two different folders

Facts:
- A verdict's reason is called `status_reason`, because a log's tool keeps `reason` for the why of a write and does not store it as a field
- The generated tool lists no options for a choice, so each choice's description has to name them
- The original of a duplicate can become a duplicate later; the check runs when the link or status changes, so a rank edit stays possible then

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Exploration`](#interface-Exploration) | type | ×2 | ×3 |  | `packages/memory-store/ts/exploration/records.ts:106` |
| [`Finding`](#interface-Finding) | type | ×2 | ×20 |  | `packages/memory-store/ts/exploration/records.ts:107` |
| [`RANKS`](#interface-RANKS) | constant | ×2 | ×3 | From the highest impact to the lowest, the order of the report. | `packages/memory-store/ts/exploration/records.ts:16` |
| [`STATUSES`](#interface-STATUSES) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:17` |
| [`EXPLORATION_RECORD`](#interface-EXPLORATION_RECORD) | constant | ×1 | ×5 |  | `packages/memory-store/ts/exploration/records.ts:94-98` |
| [`FINDING_KINDS`](#interface-FINDING_KINDS) | constant | ×1 | ×0 |  | `packages/memory-store/ts/exploration/records.ts:14` |
| [`FINDING_RECORD`](#interface-FINDING_RECORD) | constant | ×1 | ×6 |  | `packages/memory-store/ts/exploration/records.ts:100-104` |

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/records.ts:106` · type · ×2 files · ×3 uses

```ts
export type Exploration
```

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/records.ts:107` · type · ×2 files · ×20 uses

```ts
export type Finding
```

<a id="interface-RANKS"></a>

**`RANKS`** · `packages/memory-store/ts/exploration/records.ts:16` · constant · ×2 files · ×3 uses

```ts
export const RANKS
```

From the highest impact to the lowest, the order of the report.

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/records.ts:17` · constant · ×2 files · ×1 uses

```ts
export const STATUSES
```

<a id="interface-EXPLORATION_RECORD"></a>

**`EXPLORATION_RECORD`** · `packages/memory-store/ts/exploration/records.ts:94-98` · constant · ×1 files · ×5 uses

```ts
export const EXPLORATION_RECORD
```

<a id="interface-FINDING_KINDS"></a>

**`FINDING_KINDS`** · `packages/memory-store/ts/exploration/records.ts:14` · constant · ×1 files · ×0 uses

```ts
export const FINDING_KINDS
```

<a id="interface-FINDING_RECORD"></a>

**`FINDING_RECORD`** · `packages/memory-store/ts/exploration/records.ts:100-104` · constant · ×1 files · ×6 uses

```ts
export const FINDING_RECORD
```
