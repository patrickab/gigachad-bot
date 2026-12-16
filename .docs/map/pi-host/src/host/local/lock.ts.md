# `pi-host/src/host/local/lock.ts`

One writer per session file (M1): an exclusive, non-blocking `flock(2)` held for a child's lifetime.

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imported by

- [`pi-host/src/host/local/delete-turn.ts`](delete-turn.ts.md)
- [`pi-host/src/host/local/index.ts`](index.ts.md)
- [`pi-host/src/host/local/sessions.ts`](sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileLock`](#interface-FileLock) | type | ×3 | ×5 |  | `pi-host/src/host/local/lock.ts:20` |
| [`tryLockFile`](#interface-tryLockFile) | function | ×3 | ×4 | Lock an existing file exclusively, undefined when it is held elsewhere. Throws ENOENT for a missing file. | `pi-host/src/host/local/lock.ts:23-37` |

<a id="interface-FileLock"></a>

**`FileLock`** · `pi-host/src/host/local/lock.ts:20` · type · ×3 files · ×5 uses

```ts
export type FileLock
```

<a id="interface-tryLockFile"></a>

**`tryLockFile`** · `pi-host/src/host/local/lock.ts:23-37` · function · ×3 files · ×4 uses

```ts
export function tryLockFile(path: string): FileLock | undefined
```

Lock an existing file exclusively, undefined when it is held elsewhere. Throws ENOENT for a missing file.
