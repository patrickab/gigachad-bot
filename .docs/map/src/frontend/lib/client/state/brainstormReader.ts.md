# `src/frontend/lib/client/state/brainstormReader.ts`

Reads a repository's brainstorm in parts: everything live first, then an ended plan's part when a view asks for it.

A brainstorm is the factory's shared record of ideas, decisions and plans. Ended plans hold much of it and are rarely open, so the first read leaves out what hangs under them and the rest is joined in on demand.

Consumes:
- `brainstorm.get` with `foldEnded`, whose `settledPlans` names each ended plan's `key`; the texts of the other records come with it
- `brainstorm.details` for the parts of ended plans by plan id

Provides:
- The brainstorm with every loaded plan part, and the same object while nothing changed
- `settledPlans` names the ended plans not loaded; absent from a whole answer
- The load of a plan's part, shared by callers that ask while it runs; asks made in one task go in one call

Invariants:
- A late answer never replaces a held part that is already current

State:
- Per reader the last answer, the held plan parts and the running loads, in memory

Facts:
- A loaded plan's part stays shown while the part for its changed `key` loads
- A node or item in both the first answer and a part is taken from the first answer

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factoryAnswers.ts`](../../domain/factoryAnswers.ts.md)

## Imported by

- [`src/frontend/lib/client/state/factoryReads.ts`](factoryReads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createBrainstormReader`](#interface-createBrainstormReader) | function | ×1 | ×1 | The reader of the repository `params` names; `show` takes each brainstorm that gained loaded parts. | `src/frontend/lib/client/state/brainstormReader.ts:98-146` |
| [`BrainstormReader`](#interface-BrainstormReader) | interface | ×0 | ×0 | The reads of one repository's brainstorm. | `src/frontend/lib/client/state/brainstormReader.ts:12-19` |

<a id="interface-createBrainstormReader"></a>

**`createBrainstormReader`** · `src/frontend/lib/client/state/brainstormReader.ts:98-146` · function · ×1 files · ×1 uses

```ts
export function createBrainstormReader(
  params: Readonly<Record<string, unknown>>, show: (brainstorm: Brainstorm) => void,
): BrainstormReader
```

The reader of the repository `params` names; `show` takes each brainstorm that gained loaded parts.

<a id="interface-BrainstormReader"></a>

**`BrainstormReader`** · `src/frontend/lib/client/state/brainstormReader.ts:12-19` · interface · ×0 files · ×0 uses

```ts
export interface BrainstormReader
```

The reads of one repository's brainstorm.
