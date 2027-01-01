# `packages/agent-factory/src/base/base-test-kit.ts`

Test helpers shared by all of the factory's tests: git fixtures, a fake Pi engine, fake releases and fake quota.

It imports only the base layer, so that a test needing nothing above it is not selected for a change in a higher layer.

Consumes:
- `MEMORY_STORE_ROOT` and the factory home set by the test preload
- harness-bridge's Pi service client and fake native Pi

Provides:
- Per-test serial ids, git with a fixed identity, repositories copied from a template built once per process
- Git run as the factory runs it, so that a test sees a landed branch as merged where plain git sees the clean history
- A fake current release, a fake Pi engine, stand-in commands on PATH and a fake genai-host quota answer
- Running a command in the read-only view a session has, where the machine can do it
- Cleanup that kills the processes holding a test's home and removes it

Invariants:
- Loading it throws unless the factory home and memory-store root lie in the temp dir, so fixtures do not leak into the real ones

Facts:
- A repository template's key must name its whole content, and its builder leaves no linked worktree or absolute path behind, as the copy lies elsewhere
- The engine service outlives its starter: the test must stop it
- A `caseTests` body keeps its serial even when it outlives its timeout and the next test has started
- A fake release copies the package and agent definitions but links the checkout's `node_modules`

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](control-group.ts.md)
- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../../../harness-bridge/src/pi/client.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/scout-test-kit.ts`](../agents/scout-test-kit.ts.md)
- [`packages/agent-factory/src/base/store-test-kit.ts`](store-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/plan/plan-test-kit.ts`](../plan/plan-test-kit.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`git`](#interface-git) | function | ×5 | ×34 |  | `packages/agent-factory/src/base/base-test-kit.ts:95-97` |
| [`restoreEnv`](#interface-restoreEnv) | function | ×4 | ×4 | Sets the environment back to `saved`: a variable set since is removed. | `packages/agent-factory/src/base/base-test-kit.ts:105-108` |
| [`until`](#interface-until) | function | ×4 | ×6 |  | `packages/agent-factory/src/base/base-test-kit.ts:146-152` |
| [`GIT_ENV`](#interface-GIT_ENV) | constant | ×3 | ×5 | The git identity and config every fixture runs git with. | `packages/agent-factory/src/base/base-test-kit.ts:86-93` |
| [`copyRepoTemplate`](#interface-copyRepoTemplate) | function | ×3 | ×3 | Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,… | `packages/agent-factory/src/base/base-test-kit.ts:222-236` |
| [`removeHome`](#interface-removeHome) | function | ×3 | ×3 | Stops every process whose command line holds `home` (a unique temporary directory), then removes it. | `packages/agent-factory/src/base/base-test-kit.ts:119-144` |
| [`caseDigits`](#interface-caseDigits) | constant | ×2 | ×4 | `n` as the last group of an id: 12 digits. | `packages/agent-factory/src/base/base-test-kit.ts:69` |
| [`caseSerial`](#interface-caseSerial) | constant | ×2 | ×7 | The running test's serial, 1 and up; 0 outside a `caseTests` body. | `packages/agent-factory/src/base/base-test-kit.ts:66` |
| [`FakePiEngine`](#interface-FakePiEngine) | type | ×1 | ×2 | A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir. | `packages/agent-factory/src/base/base-test-kit.ts:250-257` |
| [`RUN`](#interface-RUN) | constant | ×1 | ×4 | Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these… | `packages/agent-factory/src/base/base-test-kit.ts:184` |
| [`caseTests`](#interface-caseTests) | function | ×1 | ×2 | A `test` whose body (after `setup`, when given) runs in a scope of its own. | `packages/agent-factory/src/base/base-test-kit.ts:72-83` |
| [`commitSettings`](#interface-commitSettings) | function | ×1 | ×1 | Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory… | `packages/agent-factory/src/base/base-test-kit.ts:239-247` |
| [`factoryGit`](#interface-factoryGit) | function | ×1 | ×1 | `git` as the factory runs it: a landed branch counts as merged (`LANDED_HISTORY_ENV`), where `git` sees the clean… | `packages/agent-factory/src/base/base-test-kit.ts:100-102` |
| [`fakePiEngine`](#interface-fakePiEngine) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/base-test-kit.ts:259-269` |
| [`noted`](#interface-noted) | function | ×1 | ×3 | What the played agents and stand-in runners of this test noted of `kind` (`$FACTORY_FAKE_PI_LOG`), oldest first. | `packages/agent-factory/src/base/base-test-kit.ts:187-194` |
| [`REAL_SYSTEMD_PATH`](#interface-REAL_SYSTEMD_PATH) | constant | ×0 | ×0 | The PATH the tests started with, with the real `systemd-run`. | `packages/agent-factory/src/base/base-test-kit.ts:48` |
| [`assignAgentValues`](#interface-assignAgentValues) | function | ×0 | ×0 | Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo. | `packages/agent-factory/src/base/base-test-kit.ts:200-212` |
| [`expectError`](#interface-expectError) | function | ×0 | ×0 |  | `packages/agent-factory/src/base/base-test-kit.ts:179-181` |
| [`failure`](#interface-failure) | function | ×0 | ×0 | The `FactoryError` `promise` rejects with. | `packages/agent-factory/src/base/base-test-kit.ts:170-177` |
| [`inReadOnlyView`](#interface-inReadOnlyView) | function | ×0 | ×0 | `command` in a session's read-only view of `workspace`, mounted as harness-bridge does it (`pi/launch.ts`). | `packages/agent-factory/src/base/base-test-kit.ts:51-53` |
| [`isReadOnlyViewTestable`](#interface-isReadOnlyViewTestable) | function | ×0 | ×0 | Whether this machine can mount the view and has a user manager that starts what leaves it. | `packages/agent-factory/src/base/base-test-kit.ts:56-60` |
| [`makeCurrentRelease`](#interface-makeCurrentRelease) | function | ×0 | ×0 | Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.… | `packages/agent-factory/src/base/base-test-kit.ts:279-290` |
| [`playQuota`](#interface-playQuota) | function | ×0 | ×0 | Stands in for genai-host's `GET /usage`: answers `answer`, or fails with it, and `GET /usage/credit` with… | `packages/agent-factory/src/base/base-test-kit.ts:155-167` |
| [`prompts`](#interface-prompts) | constant | ×0 | ×0 | The prompts the stand-in task runners got, oldest first. | `packages/agent-factory/src/base/base-test-kit.ts:197` |
| [`putCommandOnPath`](#interface-putCommandOnPath) | function | ×0 | ×0 | Puts the shell script `script` (with its `#!` line) first on PATH as the command `name`; answers its new folder. | `packages/agent-factory/src/base/base-test-kit.ts:111-116` |
| [`withoutFakeSystemd`](#interface-withoutFakeSystemd) | constant | ×0 | ×0 | `path` (a PATH) without the folder of the fake `systemd-run` that `test-preload.ts` puts first. | `packages/agent-factory/src/base/base-test-kit.ts:45` |

<a id="interface-git"></a>

**`git`** · `packages/agent-factory/src/base/base-test-kit.ts:95-97` · function · ×5 files · ×34 uses

```ts
export function git(cwd: string, ...args: string[]): string
```

<a id="interface-restoreEnv"></a>

**`restoreEnv`** · `packages/agent-factory/src/base/base-test-kit.ts:105-108` · function · ×4 files · ×4 uses

```ts
export function restoreEnv(saved: NodeJS.ProcessEnv): void
```

Sets the environment back to `saved`: a variable set since is removed.

<a id="interface-until"></a>

**`until`** · `packages/agent-factory/src/base/base-test-kit.ts:146-152` · function · ×4 files · ×6 uses

```ts
export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void>
```

<a id="interface-GIT_ENV"></a>

**`GIT_ENV`** · `packages/agent-factory/src/base/base-test-kit.ts:86-93` · constant · ×3 files · ×5 uses

```ts
export const GIT_ENV
```

The git identity and config every fixture runs git with.

<a id="interface-copyRepoTemplate"></a>

**`copyRepoTemplate`** · `packages/agent-factory/src/base/base-test-kit.ts:222-236` · function · ×3 files · ×3 uses

```ts
export function copyRepoTemplate(repo: string, key: string, build: (template: string) => void): void
```

Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,
so a key names the whole content; each repo is a copy of its own. `build` leaves no linked worktree and no absolute
path behind: the copy lies elsewhere.

<a id="interface-removeHome"></a>

**`removeHome`** · `packages/agent-factory/src/base/base-test-kit.ts:119-144` · function · ×3 files · ×3 uses

```ts
export function removeHome(home: string): void
```

Stops every process whose command line holds `home` (a unique temporary directory), then removes it.

<a id="interface-caseDigits"></a>

**`caseDigits`** · `packages/agent-factory/src/base/base-test-kit.ts:69` · constant · ×2 files · ×4 uses

```ts
export const caseDigits
```

`n` as the last group of an id: 12 digits.

<a id="interface-caseSerial"></a>

**`caseSerial`** · `packages/agent-factory/src/base/base-test-kit.ts:66` · constant · ×2 files · ×7 uses

```ts
export const caseSerial
```

The running test's serial, 1 and up; 0 outside a `caseTests` body.

<a id="interface-FakePiEngine"></a>

**`FakePiEngine`** · `packages/agent-factory/src/base/base-test-kit.ts:250-257` · type · ×1 files · ×2 uses

```ts
export type FakePiEngine
```

A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir.

<a id="interface-RUN"></a>

**`RUN`** · `packages/agent-factory/src/base/base-test-kit.ts:184` · constant · ×1 files · ×4 uses

```ts
export const RUN
```

Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these runners.

<a id="interface-caseTests"></a>

**`caseTests`** · `packages/agent-factory/src/base/base-test-kit.ts:72-83` · function · ×1 files · ×2 uses

```ts
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void
```

A `test` whose body (after `setup`, when given) runs in a scope of its own.

<a id="interface-commitSettings"></a>

**`commitSettings`** · `packages/agent-factory/src/base/base-test-kit.ts:239-247` · function · ×1 files · ×1 uses

```ts
export function commitSettings(repo: string, settings: StoredSettings): void
```

Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory reads it.

<a id="interface-factoryGit"></a>

**`factoryGit`** · `packages/agent-factory/src/base/base-test-kit.ts:100-102` · function · ×1 files · ×1 uses

```ts
export function factoryGit(cwd: string, ...args: string[]): string
```

`git` as the factory runs it: a landed branch counts as merged (`LANDED_HISTORY_ENV`), where `git` sees the clean history.

<a id="interface-fakePiEngine"></a>

**`fakePiEngine`** · `packages/agent-factory/src/base/base-test-kit.ts:259-269` · function · ×1 files · ×1 uses

```ts
export function fakePiEngine(dir: string): FakePiEngine
```

<a id="interface-noted"></a>

**`noted`** · `packages/agent-factory/src/base/base-test-kit.ts:187-194` · function · ×1 files · ×3 uses

```ts
export function noted<T = unknown>(kind: string): T[]
```

What the played agents and stand-in runners of this test noted of `kind` (`$FACTORY_FAKE_PI_LOG`), oldest first.

<a id="interface-REAL_SYSTEMD_PATH"></a>

**`REAL_SYSTEMD_PATH`** · `packages/agent-factory/src/base/base-test-kit.ts:48` · constant · ×0 files · ×0 uses

```ts
export const REAL_SYSTEMD_PATH
```

The PATH the tests started with, with the real `systemd-run`.

<a id="interface-assignAgentValues"></a>

**`assignAgentValues`** · `packages/agent-factory/src/base/base-test-kit.ts:200-212` · function · ×0 files · ×0 uses

```ts
export function assignAgentValues(values: Record<string, string>): () => void
```

Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo.

<a id="interface-expectError"></a>

**`expectError`** · `packages/agent-factory/src/base/base-test-kit.ts:179-181` · function · ×0 files · ×0 uses

```ts
export async function expectError(promise: Promise<unknown>, code: FactoryError["code"]): Promise<void>
```

<a id="interface-failure"></a>

**`failure`** · `packages/agent-factory/src/base/base-test-kit.ts:170-177` · function · ×0 files · ×0 uses

```ts
export async function failure(promise: Promise<unknown>): Promise<FactoryError>
```

The `FactoryError` `promise` rejects with.

<a id="interface-inReadOnlyView"></a>

**`inReadOnlyView`** · `packages/agent-factory/src/base/base-test-kit.ts:51-53` · function · ×0 files · ×0 uses

```ts
export function inReadOnlyView(workspace: string, command: string[]): string[]
```

`command` in a session's read-only view of `workspace`, mounted as harness-bridge does it (`pi/launch.ts`).

<a id="interface-isReadOnlyViewTestable"></a>

**`isReadOnlyViewTestable`** · `packages/agent-factory/src/base/base-test-kit.ts:56-60` · function · ×0 files · ×0 uses

```ts
export async function isReadOnlyViewTestable(): Promise<boolean>
```

Whether this machine can mount the view and has a user manager that starts what leaves it.

<a id="interface-makeCurrentRelease"></a>

**`makeCurrentRelease`** · `packages/agent-factory/src/base/base-test-kit.ts:279-290` · function · ×0 files · ×0 uses

```ts
export function makeCurrentRelease(commit: string): string
```

Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.
Its package and the agents' definitions are copies, free to be broken by a test; the packages it depends on are the
checkout's own.

<a id="interface-playQuota"></a>

**`playQuota`** · `packages/agent-factory/src/base/base-test-kit.ts:155-167` · function · ×0 files · ×0 uses

```ts
export function playQuota(answer: object | Error, isCreditAvailable = false)
```

Stands in for genai-host's `GET /usage`: answers `answer`, or fails with it, and `GET /usage/credit` with `isCreditAvailable`; other requests go through. The caller restores it.

<a id="interface-prompts"></a>

**`prompts`** · `packages/agent-factory/src/base/base-test-kit.ts:197` · constant · ×0 files · ×0 uses

```ts
export const prompts
```

The prompts the stand-in task runners got, oldest first.

<a id="interface-putCommandOnPath"></a>

**`putCommandOnPath`** · `packages/agent-factory/src/base/base-test-kit.ts:111-116` · function · ×0 files · ×0 uses

```ts
export function putCommandOnPath(name: string, script: string): string
```

Puts the shell script `script` (with its `#!` line) first on PATH as the command `name`; answers its new folder.

<a id="interface-withoutFakeSystemd"></a>

**`withoutFakeSystemd`** · `packages/agent-factory/src/base/base-test-kit.ts:45` · constant · ×0 files · ×0 uses

```ts
export const withoutFakeSystemd
```

`path` (a PATH) without the folder of the fake `systemd-run` that `test-preload.ts` puts first.
