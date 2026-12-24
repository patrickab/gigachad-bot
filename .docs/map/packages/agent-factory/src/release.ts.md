# `packages/agent-factory/src/release.ts`

Promotes, rolls back and reports releases: which built version of the factory this machine actually runs.
Entry: Release script: `bun src/release.ts promote | rollback | status <repo>`

The `factory` command, every runner and Pi's plugin run the release that the `current` link names, not the repository. Landing a change on the repository therefore changes nothing until someone promotes its commit with this script. A promotion builds the commit in a folder of its own, runs the end-to-end scenarios, then the one-time scripts the commit range adds, checks that the release reads this machine's state, and only then switches the link.

Consumes:
- A repository whose commit holds the factory's package, at its root or as a bun workspace member
- The releases folder of the factory home, with its links, lock and list of one-time scripts already run
- The marks of processes that loaded the plugin from a release
- git, tar, bun and pgrep on the machine

Provides:
- A `current` release that is always whole, and a `previous` one to roll back to
- The list of commits waiting for a promotion; in a monorepo only those touching the factory's package
- A release that a living process uses is never deleted, however old it is

Invariants:
- A commit's release folder appears only by renaming a finished build, so an existing one is reused and never rebuilt
- A promotion moves only to a descendant of the current release; otherwise the release is built but `current` stays
- A link is switched by renaming a fresh symlink over it, so a reader never sees a mix
- Promotion and rollback hold the same lock

State:
- `<factory home>/releases/`: one folder per commit, the links `current` and `previous`, `publish.lock`
- `one-time-scripts.done` in the same folder: scripts already run, one path per line

Facts:
- The scenario files run beside each other, a worker per file, so the slowest file sets how long a deploy waits under its lock
- Scenarios print only failures: a failed promotion quotes just the end of their output
- A one-time script is marked done before it runs, so one that fails is not run again by the next promotion
- One-time scripts stay applied when a later check fails and after a rollback; the message names them
- Only scripts named `migrate-`, `remove-`, `drop-` or `backfill-` directly in the package's `scripts/` count as one-time
- The very first promotion runs no one-time scripts, having no range to compare
- In a monorepo the links point at the package folder inside the commit's folder, and the whole bun workspace is archived because the install needs it
- A release other than the two linked ones is removed only when older than 30 days, named by no running process's command line and marked by no living process: a Pi session that loaded the plugin shows only by its mark
- An open Pi session keeps the release it started with until `/reload`

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](base/util.ts.md)

## Imported by

- [`packages/agent-factory/scripts/changed-tests.ts`](../scripts/changed-tests.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SCENARIOS_DIR`](#interface-SCENARIOS_DIR) | constant | ×1 | ×1 | The end-to-end scenario tests, relative to the repository. | `packages/agent-factory/src/release.ts:174` |
| [`ReleaseChecks`](#interface-ReleaseChecks) | interface | ×0 | ×0 | What a release passes before it becomes current. | `packages/agent-factory/src/release.ts:130-135` |
| [`promote`](#interface-promote) | function | ×0 | ×0 | Promote (contract `factory-release`): builds the release of `commit` of `repo` and, when it moves forward and passes… | `packages/agent-factory/src/release.ts:182-213` |
| [`rollback`](#interface-rollback) | function | ×0 | ×0 | Rollback: swaps `current` and `previous`. One-time scripts of the release it leaves stay applied; it names them. | `packages/agent-factory/src/release.ts:216-238` |
| [`status`](#interface-status) | function | ×0 | ×0 | Status: the current and previous release and the commits of `repo`'s `HEAD` that wait for a promotion. | `packages/agent-factory/src/release.ts:241-253` |

<a id="interface-SCENARIOS_DIR"></a>

**`SCENARIOS_DIR`** · `packages/agent-factory/src/release.ts:174` · constant · ×1 files · ×1 uses

```ts
export const SCENARIOS_DIR
```

The end-to-end scenario tests, relative to the repository.

<a id="interface-ReleaseChecks"></a>

**`ReleaseChecks`** · `packages/agent-factory/src/release.ts:130-135` · interface · ×0 files · ×0 uses

```ts
export interface ReleaseChecks
```

What a release passes before it becomes current.

<a id="interface-promote"></a>

**`promote`** · `packages/agent-factory/src/release.ts:182-213` · function · ×0 files · ×0 uses

```ts
export async function promote(repo: string, commit: string, checks: ReleaseChecks = RELEASE_CHECKS): Promise<string>
```

Promote (contract `factory-release`): builds the release of `commit` of `repo` and, when it moves forward and
passes `checks`, makes it current. Answers what it did, one line each.

<a id="interface-rollback"></a>

**`rollback`** · `packages/agent-factory/src/release.ts:216-238` · function · ×0 files · ×0 uses

```ts
export async function rollback(repo: string): Promise<string>
```

Rollback: swaps `current` and `previous`. One-time scripts of the release it leaves stay applied; it names them.

<a id="interface-status"></a>

**`status`** · `packages/agent-factory/src/release.ts:241-253` · function · ×0 files · ×0 uses

```ts
export async function status(repo: string): Promise<string>
```

Status: the current and previous release and the commits of `repo`'s `HEAD` that wait for a promotion.
