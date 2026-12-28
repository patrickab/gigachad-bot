# `packages/memory-store/ts/repo_map/checks/types.ts`

Shared data shapes for checking the repository map's pages: page states, verdicts, corrections, options and outcomes.

Consumes:
- The shape of a scout's run and of a proposed finding, as types

Provides:
- The vocabulary shared by the check pass, its log, its report reader and the report of `repo-map populate`
- The kinds of errors a checking agent can name, also used to validate its report

Invariants:
- Page states, corrections and wrong documentation are stored as JSON in the map's store: changing their shape changes what earlier records mean
- A page's path is repository-relative, and the empty string is the root overview

Facts:
- `pages` in the options selects exactly those pages, a directory without what lies below it; when it is empty, `scope` selects with everything below
- `exploration` set to null means the scouts are not asked for findings about the code
- Held pages, whose writing scout may still run, are reported as a last group without scouts

## Directory

- [`packages/memory-store/ts/repo_map/checks/`](../checks.md)

## Imports

- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/checks/verdicts.ts`](verdicts.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](../populate/report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CheckOutcome`](#interface-CheckOutcome) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/checks/types.ts:99-106` |
| [`CheckPlan`](#interface-CheckPlan) | interface | ×3 | ×7 | What a check would do. | `packages/memory-store/ts/repo_map/checks/types.ts:124-129` |
| [`ERROR_KINDS`](#interface-ERROR_KINDS) | constant | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/checks/types.ts:26` |
| [`PageKind`](#interface-PageKind) | type | ×3 | ×15 |  | `packages/memory-store/ts/repo_map/checks/types.ts:8` |
| [`SourceLine`](#interface-SourceLine) | interface | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/checks/types.ts:20-24` |
| [`WrongDocumentation`](#interface-WrongDocumentation) | interface | ×3 | ×8 | A wrong docstring, comment or README line a scout met; listed, never changed. | `packages/memory-store/ts/repo_map/checks/types.ts:40-46` |
| [`CheckGroupOutcome`](#interface-CheckGroupOutcome) | interface | ×2 | ×9 | The result of one job, or of one collected scout of an earlier run. | `packages/memory-store/ts/repo_map/checks/types.ts:85-97` |
| [`CheckPassOptions`](#interface-CheckPassOptions) | interface | ×2 | ×7 |  | `packages/memory-store/ts/repo_map/checks/types.ts:108-121` |
| [`Correction`](#interface-Correction) | interface | ×2 | ×3 | One wrong claim of a page and what replaced it. | `packages/memory-store/ts/repo_map/checks/types.ts:30-37` |
| [`PageState`](#interface-PageState) | interface | ×2 | ×13 | A page's text and the source it describes, as of one moment. | `packages/memory-store/ts/repo_map/checks/types.ts:11-18` |
| [`PageVerdict`](#interface-PageVerdict) | interface | ×2 | ×4 |  | `packages/memory-store/ts/repo_map/checks/types.ts:63-69` |
| [`StartedCheck`](#interface-StartedCheck) | interface | ×2 | ×4 |  | `packages/memory-store/ts/repo_map/checks/types.ts:48-54` |
| [`UncheckedPage`](#interface-UncheckedPage) | interface | ×2 | ×6 |  | `packages/memory-store/ts/repo_map/checks/types.ts:78-82` |
| [`Verdicts`](#interface-Verdicts) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/checks/types.ts:71-76` |
| [`ErrorKind`](#interface-ErrorKind) | type | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/checks/types.ts:27` |
| [`SettledCheck`](#interface-SettledCheck) | interface | ×1 | ×5 |  | `packages/memory-store/ts/repo_map/checks/types.ts:56-61` |

<a id="interface-CheckOutcome"></a>

**`CheckOutcome`** · `packages/memory-store/ts/repo_map/checks/types.ts:99-106` · interface · ×3 files · ×5 uses

```ts
export interface CheckOutcome
```

<a id="interface-CheckPlan"></a>

**`CheckPlan`** · `packages/memory-store/ts/repo_map/checks/types.ts:124-129` · interface · ×3 files · ×7 uses

```ts
export interface CheckPlan
```

What a check would do.

<a id="interface-ERROR_KINDS"></a>

**`ERROR_KINDS`** · `packages/memory-store/ts/repo_map/checks/types.ts:26` · constant · ×3 files · ×3 uses

```ts
export const ERROR_KINDS
```

<a id="interface-PageKind"></a>

**`PageKind`** · `packages/memory-store/ts/repo_map/checks/types.ts:8` · type · ×3 files · ×15 uses

```ts
export type PageKind
```

<a id="interface-SourceLine"></a>

**`SourceLine`** · `packages/memory-store/ts/repo_map/checks/types.ts:20-24` · interface · ×3 files · ×3 uses

```ts
export interface SourceLine
```

<a id="interface-WrongDocumentation"></a>

**`WrongDocumentation`** · `packages/memory-store/ts/repo_map/checks/types.ts:40-46` · interface · ×3 files · ×8 uses

```ts
export interface WrongDocumentation
```

A wrong docstring, comment or README line a scout met; listed, never changed.

<a id="interface-CheckGroupOutcome"></a>

**`CheckGroupOutcome`** · `packages/memory-store/ts/repo_map/checks/types.ts:85-97` · interface · ×2 files · ×9 uses

```ts
export interface CheckGroupOutcome
```

The result of one job, or of one collected scout of an earlier run.

<a id="interface-CheckPassOptions"></a>

**`CheckPassOptions`** · `packages/memory-store/ts/repo_map/checks/types.ts:108-121` · interface · ×2 files · ×7 uses

```ts
export interface CheckPassOptions
```

<a id="interface-Correction"></a>

**`Correction`** · `packages/memory-store/ts/repo_map/checks/types.ts:30-37` · interface · ×2 files · ×3 uses

```ts
export interface Correction
```

One wrong claim of a page and what replaced it.

<a id="interface-PageState"></a>

**`PageState`** · `packages/memory-store/ts/repo_map/checks/types.ts:11-18` · interface · ×2 files · ×13 uses

```ts
export interface PageState
```

A page's text and the source it describes, as of one moment.

<a id="interface-PageVerdict"></a>

**`PageVerdict`** · `packages/memory-store/ts/repo_map/checks/types.ts:63-69` · interface · ×2 files · ×4 uses

```ts
export interface PageVerdict
```

<a id="interface-StartedCheck"></a>

**`StartedCheck`** · `packages/memory-store/ts/repo_map/checks/types.ts:48-54` · interface · ×2 files · ×4 uses

```ts
export interface StartedCheck
```

<a id="interface-UncheckedPage"></a>

**`UncheckedPage`** · `packages/memory-store/ts/repo_map/checks/types.ts:78-82` · interface · ×2 files · ×6 uses

```ts
export interface UncheckedPage
```

<a id="interface-Verdicts"></a>

**`Verdicts`** · `packages/memory-store/ts/repo_map/checks/types.ts:71-76` · interface · ×2 files · ×2 uses

```ts
export interface Verdicts
```

<a id="interface-ErrorKind"></a>

**`ErrorKind`** · `packages/memory-store/ts/repo_map/checks/types.ts:27` · type · ×1 files · ×1 uses

```ts
export type ErrorKind
```

<a id="interface-SettledCheck"></a>

**`SettledCheck`** · `packages/memory-store/ts/repo_map/checks/types.ts:56-61` · interface · ×1 files · ×5 uses

```ts
export interface SettledCheck
```
