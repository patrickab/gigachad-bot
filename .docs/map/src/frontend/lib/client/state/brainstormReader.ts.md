# `src/frontend/lib/client/state/brainstormReader.ts`

Reads a repository's brainstorm again without its settled part: what hangs under ended plans is most of the answer…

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
