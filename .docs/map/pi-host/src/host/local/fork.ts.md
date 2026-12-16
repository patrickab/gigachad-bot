# `pi-host/src/host/local/fork.ts`

Fork and clone of a session file the way Pi 1.5.2 writes them (`SessionManager.createBranchedSession`, D11).

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/host/entries.ts`](../entries.ts.md)
- [`pi-host/src/host/index.ts`](../index.ts.md)
- [`pi-host/src/host/local/paths.ts`](paths.ts.md)

## Imported by

- [`pi-host/src/host/local/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`forkSession`](#interface-forkSession) | function | ×1 | ×1 |  | `pi-host/src/host/local/fork.ts:89-114` |

<a id="interface-forkSession"></a>

**`forkSession`** · `pi-host/src/host/local/fork.ts:89-114` · function · ×1 files · ×1 uses

```ts
export async function forkSession({ sessionPath, entryId }: ForkRequest): Promise<ForkResult>
```
