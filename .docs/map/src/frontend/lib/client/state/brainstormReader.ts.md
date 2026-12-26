# `src/frontend/lib/client/state/brainstormReader.ts`

Reads a repository's brainstorm without re-downloading the part under ended plans when it did not change.

The settled part under ended plans is most of the answer and rarely changes, so the factory leaves it out while the reader still holds it.

Consumes:
- `brainstorm.get` with the `held` key of the settled part

Provides:
- The whole brainstorm, settled part merged back in, and the same object while nothing changed

State:
- Per reader the held settled part and the last answer, in memory

Facts:
- The first read of a page is whole
- Every later read still transfers the whole live part, also when nothing changed
- A factory that refuses `held` is asked for whole answers until the page reloads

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
| [`createBrainstormReader`](#interface-createBrainstormReader) | function | ×1 | ×1 | The reads of one repository's brainstorm, one after the other. | `src/frontend/lib/client/state/brainstormReader.ts:33-63` |

<a id="interface-createBrainstormReader"></a>

**`createBrainstormReader`** · `src/frontend/lib/client/state/brainstormReader.ts:33-63` · function · ×1 files · ×1 uses

```ts
export function createBrainstormReader(params: Readonly<Record<string, unknown>>): () => Promise<Brainstorm>
```

The reads of one repository's brainstorm, one after the other.
