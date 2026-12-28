# `packages/agent-factory/src/base/base-test-kit.ts`

The helpers any layer's tests share: it imports base/ alone, so a test that needs nothing above base/ is not picked for…

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](control-group.ts.md)
- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/base/util.ts`](util.ts.md)
- [`packages/harness-bridge/src/pi/client.ts`](../../../harness-bridge/src/pi/client.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/scout-test-kit.ts`](../agents/scout-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/scenarios/scenario-kit.ts`](../scenarios/scenario-kit.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`git`](#interface-git) | function | ×4 | ×33 |  | `packages/agent-factory/src/base/base-test-kit.ts:93-95` |
| [`GIT_ENV`](#interface-GIT_ENV) | constant | ×3 | ×5 | The git identity and config every fixture runs git with. | `packages/agent-factory/src/base/base-test-kit.ts:84-91` |
| [`removeHome`](#interface-removeHome) | function | ×3 | ×3 | Stops every process whose command line holds `home` (a unique temporary directory), then removes it. | `packages/agent-factory/src/base/base-test-kit.ts:104-129` |
| [`restoreEnv`](#interface-restoreEnv) | function | ×3 | ×3 | Sets the environment back to `saved`: a variable set since is removed. | `packages/agent-factory/src/base/base-test-kit.ts:98-101` |
| [`until`](#interface-until) | function | ×3 | ×4 |  | `packages/agent-factory/src/base/base-test-kit.ts:131-137` |
| [`caseDigits`](#interface-caseDigits) | constant | ×2 | ×4 | `n` as the last group of an id: 12 digits. | `packages/agent-factory/src/base/base-test-kit.ts:67` |
| [`caseSerial`](#interface-caseSerial) | constant | ×2 | ×7 | The running test's serial, 1 and up; 0 outside a `caseTests` body. | `packages/agent-factory/src/base/base-test-kit.ts:64` |
| [`copyRepoTemplate`](#interface-copyRepoTemplate) | function | ×2 | ×2 | Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,… | `packages/agent-factory/src/base/base-test-kit.ts:207-221` |
| [`FakePiEngine`](#interface-FakePiEngine) | type | ×1 | ×1 | A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir. | `packages/agent-factory/src/base/base-test-kit.ts:235-242` |
| [`RUN`](#interface-RUN) | constant | ×1 | ×4 | Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these… | `packages/agent-factory/src/base/base-test-kit.ts:169` |
| [`caseTests`](#interface-caseTests) | function | ×1 | ×2 | A `test` whose body (after `setup`, when given) runs in a scope of its own. | `packages/agent-factory/src/base/base-test-kit.ts:70-81` |
| [`commitSettings`](#interface-commitSettings) | function | ×1 | ×1 | Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory… | `packages/agent-factory/src/base/base-test-kit.ts:224-232` |
| [`fakePiEngine`](#interface-fakePiEngine) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/base-test-kit.ts:244-254` |
| [`noted`](#interface-noted) | function | ×1 | ×4 | What the played agents and stand-in runners of this test noted of `kind` (`$FAKE_PI_LOG`), oldest first. | `packages/agent-factory/src/base/base-test-kit.ts:172-179` |
| [`REAL_SYSTEMD_PATH`](#interface-REAL_SYSTEMD_PATH) | constant | ×0 | ×0 | The PATH the tests started with, with the real `systemd-run`. | `packages/agent-factory/src/base/base-test-kit.ts:46` |
| [`assignAgentValues`](#interface-assignAgentValues) | function | ×0 | ×0 | Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo. | `packages/agent-factory/src/base/base-test-kit.ts:185-197` |
| [`expectError`](#interface-expectError) | function | ×0 | ×0 |  | `packages/agent-factory/src/base/base-test-kit.ts:164-166` |
| [`failure`](#interface-failure) | function | ×0 | ×0 | The `FactoryError` `promise` rejects with. | `packages/agent-factory/src/base/base-test-kit.ts:155-162` |
| [`inReadOnlyView`](#interface-inReadOnlyView) | function | ×0 | ×0 | `command` in a session's read-only view of `workspace`, mounted as harness-bridge does it (`pi/launch.ts`). | `packages/agent-factory/src/base/base-test-kit.ts:49-51` |
| [`isReadOnlyViewTestable`](#interface-isReadOnlyViewTestable) | function | ×0 | ×0 | Whether this machine can mount the view and has a user manager that starts what leaves it. | `packages/agent-factory/src/base/base-test-kit.ts:54-58` |
| [`makeCurrentRelease`](#interface-makeCurrentRelease) | function | ×0 | ×0 | Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.… | `packages/agent-factory/src/base/base-test-kit.ts:264-275` |
| [`playQuota`](#interface-playQuota) | function | ×0 | ×0 | Stands in for genai-host's `GET /usage`: answers `answer`, or fails with it, and `GET /usage/credit` with… | `packages/agent-factory/src/base/base-test-kit.ts:140-152` |
| [`prompts`](#interface-prompts) | constant | ×0 | ×0 | The prompts the stand-in task runners got, oldest first. | `packages/agent-factory/src/base/base-test-kit.ts:182` |
| [`withoutFakeSystemd`](#interface-withoutFakeSystemd) | constant | ×0 | ×0 | `path` (a PATH) without the folder of the fake `systemd-run` that `test-preload.ts` puts first. | `packages/agent-factory/src/base/base-test-kit.ts:43` |

<a id="interface-git"></a>

**`git`** · `packages/agent-factory/src/base/base-test-kit.ts:93-95` · function · ×4 files · ×33 uses

```ts
export function git(cwd: string, ...args: string[]): string
```

<a id="interface-GIT_ENV"></a>

**`GIT_ENV`** · `packages/agent-factory/src/base/base-test-kit.ts:84-91` · constant · ×3 files · ×5 uses

```ts
export const GIT_ENV
```

The git identity and config every fixture runs git with.

<a id="interface-removeHome"></a>

**`removeHome`** · `packages/agent-factory/src/base/base-test-kit.ts:104-129` · function · ×3 files · ×3 uses

```ts
export function removeHome(home: string): void
```

Stops every process whose command line holds `home` (a unique temporary directory), then removes it.

<a id="interface-restoreEnv"></a>

**`restoreEnv`** · `packages/agent-factory/src/base/base-test-kit.ts:98-101` · function · ×3 files · ×3 uses

```ts
export function restoreEnv(saved: NodeJS.ProcessEnv): void
```

Sets the environment back to `saved`: a variable set since is removed.

<a id="interface-until"></a>

**`until`** · `packages/agent-factory/src/base/base-test-kit.ts:131-137` · function · ×3 files · ×4 uses

```ts
export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void>
```

<a id="interface-caseDigits"></a>

**`caseDigits`** · `packages/agent-factory/src/base/base-test-kit.ts:67` · constant · ×2 files · ×4 uses

```ts
export const caseDigits
```

`n` as the last group of an id: 12 digits.

<a id="interface-caseSerial"></a>

**`caseSerial`** · `packages/agent-factory/src/base/base-test-kit.ts:64` · constant · ×2 files · ×7 uses

```ts
export const caseSerial
```

The running test's serial, 1 and up; 0 outside a `caseTests` body.

<a id="interface-copyRepoTemplate"></a>

**`copyRepoTemplate`** · `packages/agent-factory/src/base/base-test-kit.ts:207-221` · function · ×2 files · ×2 uses

```ts
export function copyRepoTemplate(repo: string, key: string, build: (template: string) => void): void
```

Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,
so a key names the whole content; each repo is a copy of its own. `build` leaves no linked worktree and no absolute
path behind: the copy lies elsewhere.

<a id="interface-FakePiEngine"></a>

**`FakePiEngine`** · `packages/agent-factory/src/base/base-test-kit.ts:235-242` · type · ×1 files · ×1 uses

```ts
export type FakePiEngine
```

A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir.

<a id="interface-RUN"></a>

**`RUN`** · `packages/agent-factory/src/base/base-test-kit.ts:169` · constant · ×1 files · ×4 uses

```ts
export const RUN
```

Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these runners.

<a id="interface-caseTests"></a>

**`caseTests`** · `packages/agent-factory/src/base/base-test-kit.ts:70-81` · function · ×1 files · ×2 uses

```ts
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void
```

A `test` whose body (after `setup`, when given) runs in a scope of its own.

<a id="interface-commitSettings"></a>

**`commitSettings`** · `packages/agent-factory/src/base/base-test-kit.ts:224-232` · function · ×1 files · ×1 uses

```ts
export function commitSettings(repo: string, settings: StoredSettings): void
```

Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory reads it.

<a id="interface-fakePiEngine"></a>

**`fakePiEngine`** · `packages/agent-factory/src/base/base-test-kit.ts:244-254` · function · ×1 files · ×1 uses

```ts
export function fakePiEngine(dir: string): FakePiEngine
```

<a id="interface-noted"></a>

**`noted`** · `packages/agent-factory/src/base/base-test-kit.ts:172-179` · function · ×1 files · ×4 uses

```ts
export function noted<T = unknown>(kind: string): T[]
```

What the played agents and stand-in runners of this test noted of `kind` (`$FAKE_PI_LOG`), oldest first.

<a id="interface-REAL_SYSTEMD_PATH"></a>

**`REAL_SYSTEMD_PATH`** · `packages/agent-factory/src/base/base-test-kit.ts:46` · constant · ×0 files · ×0 uses

```ts
export const REAL_SYSTEMD_PATH
```

The PATH the tests started with, with the real `systemd-run`.

<a id="interface-assignAgentValues"></a>

**`assignAgentValues`** · `packages/agent-factory/src/base/base-test-kit.ts:185-197` · function · ×0 files · ×0 uses

```ts
export function assignAgentValues(values: Record<string, string>): () => void
```

Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo.

<a id="interface-expectError"></a>

**`expectError`** · `packages/agent-factory/src/base/base-test-kit.ts:164-166` · function · ×0 files · ×0 uses

```ts
export async function expectError(promise: Promise<unknown>, code: FactoryError["code"]): Promise<void>
```

<a id="interface-failure"></a>

**`failure`** · `packages/agent-factory/src/base/base-test-kit.ts:155-162` · function · ×0 files · ×0 uses

```ts
export async function failure(promise: Promise<unknown>): Promise<FactoryError>
```

The `FactoryError` `promise` rejects with.

<a id="interface-inReadOnlyView"></a>

**`inReadOnlyView`** · `packages/agent-factory/src/base/base-test-kit.ts:49-51` · function · ×0 files · ×0 uses

```ts
export function inReadOnlyView(workspace: string, command: string[]): string[]
```

`command` in a session's read-only view of `workspace`, mounted as harness-bridge does it (`pi/launch.ts`).

<a id="interface-isReadOnlyViewTestable"></a>

**`isReadOnlyViewTestable`** · `packages/agent-factory/src/base/base-test-kit.ts:54-58` · function · ×0 files · ×0 uses

```ts
export async function isReadOnlyViewTestable(): Promise<boolean>
```

Whether this machine can mount the view and has a user manager that starts what leaves it.

<a id="interface-makeCurrentRelease"></a>

**`makeCurrentRelease`** · `packages/agent-factory/src/base/base-test-kit.ts:264-275` · function · ×0 files · ×0 uses

```ts
export function makeCurrentRelease(commit: string): string
```

Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.
Its package and the agents' definitions are copies, free to be broken by a test; the packages it depends on are the
checkout's own.

<a id="interface-playQuota"></a>

**`playQuota`** · `packages/agent-factory/src/base/base-test-kit.ts:140-152` · function · ×0 files · ×0 uses

```ts
export function playQuota(answer: object | Error, isCreditAvailable = false)
```

Stands in for genai-host's `GET /usage`: answers `answer`, or fails with it, and `GET /usage/credit` with `isCreditAvailable`; other requests go through. The caller restores it.

<a id="interface-prompts"></a>

**`prompts`** · `packages/agent-factory/src/base/base-test-kit.ts:182` · constant · ×0 files · ×0 uses

```ts
export const prompts
```

The prompts the stand-in task runners got, oldest first.

<a id="interface-withoutFakeSystemd"></a>

**`withoutFakeSystemd`** · `packages/agent-factory/src/base/base-test-kit.ts:43` · constant · ×0 files · ×0 uses

```ts
export const withoutFakeSystemd
```

`path` (a PATH) without the folder of the fake `systemd-run` that `test-preload.ts` puts first.
