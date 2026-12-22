# `packages/agent-factory/src/release.ts`

Releases of the factory (contract `factory-release`): the code the `factory` command, every runner and Pi's plugin run…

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
