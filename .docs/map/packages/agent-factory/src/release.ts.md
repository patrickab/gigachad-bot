# `packages/agent-factory/src/release.ts`

Promotes, rolls back and reports releases: which built version of the factory this machine actually runs
Entry: Release script: `bun src/release.ts promote | rollback | status | dirs <repo>`

The `factory` command, a newly loaded Pi plugin and each new wave runner run the release that the `current` link names, not the repository; a process that already runs keeps its own, and the task runners of a wave start from the release of the wave's live runner. Landing a change on the repository therefore changes nothing until a promotion reaches its commit. A promotion builds the commit in a folder of its own, runs the end-to-end scenarios, then the one-time scripts the commit range adds, checks that the release reads this machine's state, and only then switches the link.

Consumes:
- A repository whose commit holds the factory's package, at its root or as a bun workspace member
- The releases folder of the factory home, with its links, lock and list of one-time scripts already run
- The marks of processes that loaded the plugin from a release
- git, tar, bun and pgrep on the machine

Provides:
- A `current` release that was built whole and passed its checks, and a `previous` one to roll back to
- The commits of the repository's `HEAD` waiting for a promotion; in a monorepo only those touching the factory's package or a workspace package it depends on
- The folders the factory runs on in a commit (`dirs`), by which a deploy tells whether to promote
- An old release stays while a running process names it in its command line or has marked it as in use

Invariants:
- A commit's release folder appears only by renaming a finished build, so an existing one is reused and never rebuilt
- A promotion moves only to a descendant of the current release; otherwise the release is built but `current` stays
- A link is switched by renaming a fresh symlink over it, so a reader never sees a mix
- Promotion and rollback hold the same lock; status and `dirs` take none

State:
- `<factory home>/releases/`: one folder per commit, the links `current` and `previous`, `publish.lock`
- `one-time-scripts.done` in the same folder: scripts already started, one path per line

Facts:
- A one-time script is marked done before it runs, so one that fails is not run again by the next promotion
- One-time scripts stay applied when a later check fails and after a rollback; the message names them, except in a rollback whose repository cannot name the commit range
- Failing scenarios stop a promotion before any one-time script runs; the live-state check comes after them, on the state they left
- Rollback runs no checks: it only needs the previous release's folder to exist
- Only `.ts` files named `migrate-`, `remove-`, `drop-` or `backfill-` directly in the package's `scripts/` count as one-time; a file git sees as moved does not count as added
- The very first promotion runs no one-time scripts, having no range to compare
- Scenarios print only failures, because a failed promotion quotes just the end of their output
- In a monorepo the links point at the package folder inside the commit's folder, and the whole bun workspace is archived because the install needs it
- Only a promotion that switches `current` prunes: it removes releases other than the two linked ones once older than 30 days and unused
- A Pi session that loaded the plugin shows as a user only by its mark, a runner by its command line; any pgrep exit code but 0 counts as no user
- An open Pi session keeps the release it started with until `/reload`

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](base/lock.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](base/release-roots.ts.md)
- [`packages/agent-factory/src/base/release-users.ts`](base/release-users.ts.md)
- [`packages/agent-factory/src/base/run.ts`](base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](task/gates.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ReleaseChecks`](#interface-ReleaseChecks) | interface | ×0 | ×0 | What a release passes before it becomes current. | `packages/agent-factory/src/release.ts:135-140` |
| [`SCENARIOS_DIR`](#interface-SCENARIOS_DIR) | constant | ×0 | ×0 | The end-to-end scenario tests, relative to the repository. | `packages/agent-factory/src/release.ts:188` |
| [`dirs`](#interface-dirs) | function | ×0 | ×0 | The folders the factory runs on in `commit`, one per line. | `packages/agent-factory/src/release.ts:270-273` |
| [`promote`](#interface-promote) | function | ×0 | ×0 | Promote (contract `factory-release`): builds the release of `commit` of `repo` and, when it moves forward and passes… | `packages/agent-factory/src/release.ts:196-227` |
| [`releasePaths`](#interface-releasePaths) | function | ×0 | ×0 | The paths a release of a factory in `packageDir` archives: the whole tree at the root; in a monorepo the bun workspace… | `packages/agent-factory/src/release.ts:58-64` |
| [`rollback`](#interface-rollback) | function | ×0 | ×0 | Rollback: swaps `current` and `previous`. One-time scripts of the release it leaves stay applied; it names them. | `packages/agent-factory/src/release.ts:230-252` |
| [`status`](#interface-status) | function | ×0 | ×0 | Status: the current and previous release and the commits of `repo`'s `HEAD` that wait for a promotion. | `packages/agent-factory/src/release.ts:255-267` |

<a id="interface-ReleaseChecks"></a>

**`ReleaseChecks`** · `packages/agent-factory/src/release.ts:135-140` · interface · ×0 files · ×0 uses

```ts
export interface ReleaseChecks
```

What a release passes before it becomes current.

<a id="interface-SCENARIOS_DIR"></a>

**`SCENARIOS_DIR`** · `packages/agent-factory/src/release.ts:188` · constant · ×0 files · ×0 uses

```ts
export const SCENARIOS_DIR
```

The end-to-end scenario tests, relative to the repository.

<a id="interface-dirs"></a>

**`dirs`** · `packages/agent-factory/src/release.ts:270-273` · function · ×0 files · ×0 uses

```ts
export async function dirs(repo: string, commit: string): Promise<string>
```

The folders the factory runs on in `commit`, one per line.

<a id="interface-promote"></a>

**`promote`** · `packages/agent-factory/src/release.ts:196-227` · function · ×0 files · ×0 uses

```ts
export async function promote(repo: string, commit: string, checks: ReleaseChecks = RELEASE_CHECKS): Promise<string>
```

Promote (contract `factory-release`): builds the release of `commit` of `repo` and, when it moves forward and
passes `checks`, makes it current. Answers what it did, one line each.

<a id="interface-releasePaths"></a>

**`releasePaths`** · `packages/agent-factory/src/release.ts:58-64` · function · ×0 files · ×0 uses

```ts
export async function releasePaths(repo: string, commit: string, packageDir: string): Promise<string[]>
```

The paths a release of a factory in `packageDir` archives: the whole tree at the root; in a monorepo the bun
workspace (root manifest, lockfile, bunfig and every workspace member), which `bun install` needs whole.

<a id="interface-rollback"></a>

**`rollback`** · `packages/agent-factory/src/release.ts:230-252` · function · ×0 files · ×0 uses

```ts
export async function rollback(repo: string): Promise<string>
```

Rollback: swaps `current` and `previous`. One-time scripts of the release it leaves stay applied; it names them.

<a id="interface-status"></a>

**`status`** · `packages/agent-factory/src/release.ts:255-267` · function · ×0 files · ×0 uses

```ts
export async function status(repo: string): Promise<string>
```

Status: the current and previous release and the commits of `repo`'s `HEAD` that wait for a promotion.
