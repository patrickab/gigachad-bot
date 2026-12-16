# `pi-host/src/host/local/delete-turn.ts`

Deleting a turn from a session file on this machine (conversation unification, wave pi/1): delete means gone from disk,…

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/host/index.ts`](../index.ts.md)
- [`pi-host/src/host/local/lock.ts`](lock.ts.md)
- [`pi-host/src/host/local/paths.ts`](paths.ts.md)
- [`pi-host/src/host/local/search.ts`](search.ts.md)
- [`pi-host/src/host/local/sessions.ts`](sessions.ts.md)
- [`pi-host/src/host/local/turns.ts`](turns.ts.md)
- [`pi-host/src/media.ts`](../../media.ts.md)

## Imported by

- [`pi-host/src/host/local/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deleteTurn`](#interface-deleteTurn) | function | ×1 | ×1 | `Host.deleteTurn` on this machine, see `DeleteTurnRequest` and `DeleteTurnResult`. `beforeRename` is a test hook… | `pi-host/src/host/local/delete-turn.ts:160-243` |

<a id="interface-deleteTurn"></a>

**`deleteTurn`** · `pi-host/src/host/local/delete-turn.ts:160-243` · function · ×1 files · ×1 uses

```ts
export async function deleteTurn(
  { sessionPath, entryId, through, dryRun }: DeleteTurnRequest,
  beforeRename: () => Promise<void> = async () => undefined,
  scan: typeof unheld = unheld,
): Promise<DeleteTurnResult>
```

`Host.deleteTurn` on this machine, see `DeleteTurnRequest` and `DeleteTurnResult`. `beforeRename` is a test hook
between the temp file's write and the rename.
