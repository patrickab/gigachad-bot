# `packages/memory-store/ts/exploration/records.ts`

Defines what an exploration and a finding consist of, and the rules a finding, its verdict and resolution must keep.

An exploration is one search for problems in a repository, a finding one problem in it, proposed by a finder and settled by a judge; a resolution says what became of it afterwards. The field descriptions double as the instructions agents read in the generated tool.

Consumes:
- The log primitive's contract: it runs `validate` on a write and refuses a missing required field itself, while a blank one passes it

Provides:
- The kinds, ranks, statuses and resolutions of findings, with ranks in the order the report uses
- The one decision whether a finding is resolved: its own resolution, or for a duplicate that of the finding it repeats, through a chain
- Whether that resolution says the problem is gone (fixed or obsolete) and was not dropped on purpose
- Refusals with code `invalid` that name the field and the broken rule

Invariants:
- Rules for all write paths belong in `validate`, not in a role's schema: a direct write to the log passes no schema
- A status change brings its own reason and cannot go back to proposed
- A duplicate names another finding of the exploration, which is not itself a duplicate when the link is set
- The four resolution fields are set together and emptied together; a resolution never changes the status
- A boundary is allowed for kind `structure` alone and names at least two different folders

Facts:
- `validate` sees raw replayed items: the boundary and resolution fields are undefined on a finding stored before they existed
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
| [`Exploration`](#interface-Exploration) | type | ×2 | ×3 |  | `packages/memory-store/ts/exploration/records.ts:155` |
| [`FINDING_KINDS`](#interface-FINDING_KINDS) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:16` |
| [`Finding`](#interface-Finding) | type | ×2 | ×26 |  | `packages/memory-store/ts/exploration/records.ts:156` |
| [`RANKS`](#interface-RANKS) | constant | ×2 | ×3 | From the highest impact to the lowest, the order of the report. | `packages/memory-store/ts/exploration/records.ts:18` |
| [`STATUSES`](#interface-STATUSES) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:19` |
| [`isResolved`](#interface-isResolved) | function | ×2 | ×4 |  | `packages/memory-store/ts/exploration/records.ts:108-110` |
| [`EXPLORATION_RECORD`](#interface-EXPLORATION_RECORD) | constant | ×1 | ×5 |  | `packages/memory-store/ts/exploration/records.ts:143-147` |
| [`FINDING_RECORD`](#interface-FINDING_RECORD) | constant | ×1 | ×6 |  | `packages/memory-store/ts/exploration/records.ts:149-153` |
| [`OPEN_RESOLUTION`](#interface-OPEN_RESOLUTION) | constant | ×1 | ×3 | The resolution fields of a finding that has none. | `packages/memory-store/ts/exploration/records.ts:23` |
| [`RESOLUTIONS`](#interface-RESOLUTIONS) | constant | ×1 | ×0 |  | `packages/memory-store/ts/exploration/records.ts:20` |
| [`isResolvedAsGone`](#interface-isResolvedAsGone) | function | ×1 | ×1 | Whether `finding` is resolved because its problem is gone from the source, not dropped on purpose. | `packages/memory-store/ts/exploration/records.ts:113-116` |
| [`resolvingFinding`](#interface-resolvingFinding) | function | ×1 | ×1 | The finding whose resolution resolves `finding`: itself, or for a duplicate the one it repeats, through a chain of… | `packages/memory-store/ts/exploration/records.ts:101-106` |

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/records.ts:155` · type · ×2 files · ×3 uses

```ts
export type Exploration
```

<a id="interface-FINDING_KINDS"></a>

**`FINDING_KINDS`** · `packages/memory-store/ts/exploration/records.ts:16` · constant · ×2 files · ×1 uses

```ts
export const FINDING_KINDS
```

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/records.ts:156` · type · ×2 files · ×26 uses

```ts
export type Finding
```

<a id="interface-RANKS"></a>

**`RANKS`** · `packages/memory-store/ts/exploration/records.ts:18` · constant · ×2 files · ×3 uses

```ts
export const RANKS
```

From the highest impact to the lowest, the order of the report.

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/records.ts:19` · constant · ×2 files · ×1 uses

```ts
export const STATUSES
```

<a id="interface-isResolved"></a>

**`isResolved`** · `packages/memory-store/ts/exploration/records.ts:108-110` · function · ×2 files · ×4 uses

```ts
export function isResolved(finding: Finding, findings: readonly Finding[]): boolean
```

<a id="interface-EXPLORATION_RECORD"></a>

**`EXPLORATION_RECORD`** · `packages/memory-store/ts/exploration/records.ts:143-147` · constant · ×1 files · ×5 uses

```ts
export const EXPLORATION_RECORD
```

<a id="interface-FINDING_RECORD"></a>

**`FINDING_RECORD`** · `packages/memory-store/ts/exploration/records.ts:149-153` · constant · ×1 files · ×6 uses

```ts
export const FINDING_RECORD
```

<a id="interface-OPEN_RESOLUTION"></a>

**`OPEN_RESOLUTION`** · `packages/memory-store/ts/exploration/records.ts:23` · constant · ×1 files · ×3 uses

```ts
export const OPEN_RESOLUTION
```

The resolution fields of a finding that has none.

<a id="interface-RESOLUTIONS"></a>

**`RESOLUTIONS`** · `packages/memory-store/ts/exploration/records.ts:20` · constant · ×1 files · ×0 uses

```ts
export const RESOLUTIONS
```

<a id="interface-isResolvedAsGone"></a>

**`isResolvedAsGone`** · `packages/memory-store/ts/exploration/records.ts:113-116` · function · ×1 files · ×1 uses

```ts
export function isResolvedAsGone(finding: Finding, findings: readonly Finding[]): boolean
```

Whether `finding` is resolved because its problem is gone from the source, not dropped on purpose.

<a id="interface-resolvingFinding"></a>

**`resolvingFinding`** · `packages/memory-store/ts/exploration/records.ts:101-106` · function · ×1 files · ×1 uses

```ts
export function resolvingFinding(finding: Finding, findings: readonly Finding[]): Finding | undefined
```

The finding whose resolution resolves `finding`: itself, or for a duplicate the one it repeats, through a chain of
duplicates; undefined while `finding` is open.
