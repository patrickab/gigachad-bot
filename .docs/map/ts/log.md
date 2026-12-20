# `ts/log`

Append-only JSON-lines log primitive with typed items, schemas, optional kept fold and a generated agent tool.

Provides the log primitive: a `.jsonl` file of actions on items of one record type, from which state is replayed and rendered through a schema. A role bundles logs into one generated agent tool. Writes are made safe with a pid lock plus an in-process queue, and an optional fold keeps derived state in a side file that is rebuilt when stale. The index file is the single surface the library entry imports from.

## Boundaries

- Consumed by other ts/ code through index.ts
- Does not depend on the memory store

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`index.ts`](log/index.ts.md)     | Log surface: re-exports everything of the records module. |
| [`records.ts`](log/records.ts.md) | The log primitive: append-only JSON-lines logs of typed items with schemas, optional kept fold, and an agent tool. |

## Imports from

- [`ts/`](../ts.md)

## Imported by

- [`ts/`](../ts.md)
