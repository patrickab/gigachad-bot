# `src/frontend/lib/client/state/brainstormReader.ts`

Reads a repository's brainstorm in parts: a small answer first, then its long texts and the ended plans views ask for.

A brainstorm is the factory's shared record of ideas, decisions and plans. The whole answer takes megabytes, most of it under ended plans that nobody has open, so views get the slim answer at once and the rest is joined to it as it arrives.

Consumes:
- `brainstorm.get` with `slim`, whose `settledPlans` marks an answer as slim and names each ended plan's `key`
- `brainstorm.details` for texts by item id and for plan parts by plan id

Provides:
- The brainstorm with every loaded text and part, and the same object while nothing changed
- `unloadedTextIds` and `settledPlans` name what is not loaded; both are absent from a whole answer
- The load of a plan's part, shared by callers that ask while it runs

Invariants:
- A held text is shown only for the `seq` it was loaded for
- Texts and plan parts go in separate calls: one that names plans builds the factory's graph and takes over a second
- A late answer never replaces a held detail that is already current

State:
- Per reader the last slim answer, the held texts and parts and the running loads, in memory

Facts:
- A loaded plan's part stays shown while the part for its changed `key` loads
- A failed or missing detail is not asked for again by itself: the load after the next read, or the next `loadPlan`, does it
- A node or item in both the slim answer and a part is taken from the slim answer
- A factory that refuses `slim` is asked for whole answers until the page reloads

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../domain/factoryAnswers.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createBrainstormReader`](#interface-createBrainstormReader) | function | ×1 | ×1 | The reader of the repository `params` names; `show` takes each brainstorm that gained loaded texts or parts. | `src/frontend/lib/client/state/brainstormReader.ts:104-193` |
| [`BrainstormReader`](#interface-BrainstormReader) | interface | ×0 | ×0 | The reads of one repository's brainstorm. | `src/frontend/lib/client/state/brainstormReader.ts:18-25` |

<a id="interface-createBrainstormReader"></a>

**`createBrainstormReader`** · `src/frontend/lib/client/state/brainstormReader.ts:104-193` · function · ×1 files · ×1 uses

```ts
export function createBrainstormReader(
  params: Readonly<Record<string, unknown>>, show: (brainstorm: Brainstorm) => void,
): BrainstormReader
```

The reader of the repository `params` names; `show` takes each brainstorm that gained loaded texts or parts.

<a id="interface-BrainstormReader"></a>

**`BrainstormReader`** · `src/frontend/lib/client/state/brainstormReader.ts:18-25` · interface · ×0 files · ×0 uses

```ts
export interface BrainstormReader
```

The reads of one repository's brainstorm.
