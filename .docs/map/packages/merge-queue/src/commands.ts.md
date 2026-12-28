# `packages/merge-queue/src/commands.ts`

The shape of the command runner a caller hands to the merge queue, and the git call made through it.

The package spawns nothing itself, so that the caller decides how commands run and whether a cancel may stop them.

Consumes:
- The caller's command runner, one for cancellable work and one for work a cancel must not cut

Provides:
- A git call that returns trimmed output or throws with the command and its output
- The shared git directory of a checkout

Facts:
- The types are structural, so the factory's runner fits them as it is

## Directory

- [`packages/merge-queue/src/`](../src.md)

## Imported by

- [`packages/merge-queue/src/batch.ts`](batch.ts.md)
- [`packages/merge-queue/src/index.ts`](index.ts.md)
- [`packages/merge-queue/src/move.ts`](move.ts.md)
- [`packages/merge-queue/src/queue.ts`](queue.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Commands`](#interface-Commands) | interface | ×3 | ×5 |  | `packages/merge-queue/src/commands.ts:14-21` |
| [`CommandResult`](#interface-CommandResult) | interface | ×2 | ×4 | Command running as provided by the caller, who decides how commands are spawned and cancelled. | `packages/merge-queue/src/commands.ts:2-10` |
| [`Exec`](#interface-Exec) | type | ×2 | ×1 |  | `packages/merge-queue/src/commands.ts:12` |
| [`gitCommonDir`](#interface-gitCommonDir) | function | ×2 | ×4 |  | `packages/merge-queue/src/commands.ts:36-38` |
| [`isSuccess`](#interface-isSuccess) | function | ×2 | ×3 |  | `packages/merge-queue/src/commands.ts:23-25` |
| [`MAX_STDOUT_CHARS`](#interface-MAX_STDOUT_CHARS) | constant | ×1 | ×1 |  | `packages/merge-queue/src/commands.ts:27` |
| [`git`](#interface-git) | function | ×1 | ×2 | Runs git and returns its trimmed output; throws when the command fails. | `packages/merge-queue/src/commands.ts:30-34` |

<a id="interface-Commands"></a>

**`Commands`** · `packages/merge-queue/src/commands.ts:14-21` · interface · ×3 files · ×5 uses

```ts
export interface Commands
```

<a id="interface-CommandResult"></a>

**`CommandResult`** · `packages/merge-queue/src/commands.ts:2-10` · interface · ×2 files · ×4 uses

```ts
export interface CommandResult
```

Command running as provided by the caller, who decides how commands are spawned and cancelled.

<a id="interface-Exec"></a>

**`Exec`** · `packages/merge-queue/src/commands.ts:12` · type · ×2 files · ×1 uses

```ts
export type Exec
```

<a id="interface-gitCommonDir"></a>

**`gitCommonDir`** · `packages/merge-queue/src/commands.ts:36-38` · function · ×2 files · ×4 uses

```ts
export function gitCommonDir(exec: Exec, cwd: string): Promise<string>
```

<a id="interface-isSuccess"></a>

**`isSuccess`** · `packages/merge-queue/src/commands.ts:23-25` · function · ×2 files · ×3 uses

```ts
export function isSuccess(result: CommandResult): boolean
```

<a id="interface-MAX_STDOUT_CHARS"></a>

**`MAX_STDOUT_CHARS`** · `packages/merge-queue/src/commands.ts:27` · constant · ×1 files · ×1 uses

```ts
export const MAX_STDOUT_CHARS
```

<a id="interface-git"></a>

**`git`** · `packages/merge-queue/src/commands.ts:30-34` · function · ×1 files · ×2 uses

```ts
export async function git(exec: Exec, cwd: string, args: string[]): Promise<string>
```

Runs git and returns its trimmed output; throws when the command fails.
