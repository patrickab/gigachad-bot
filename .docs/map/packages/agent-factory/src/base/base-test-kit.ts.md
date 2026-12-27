# `packages/agent-factory/src/base/base-test-kit.ts`

The helpers any layer's tests share: it imports base/ alone, so a test that needs nothing above base/ is not picked for…

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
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
| [`git`](#interface-git) | function | ×4 | ×33 |  | `packages/agent-factory/src/base/base-test-kit.ts:70-72` |
| [`GIT_ENV`](#interface-GIT_ENV) | constant | ×3 | ×5 | The git identity and config every fixture runs git with. | `packages/agent-factory/src/base/base-test-kit.ts:61-68` |
| [`removeHome`](#interface-removeHome) | function | ×3 | ×3 | Stops every process whose command line holds `home` (a unique temporary directory), then removes it. | `packages/agent-factory/src/base/base-test-kit.ts:81-106` |
| [`restoreEnv`](#interface-restoreEnv) | function | ×3 | ×3 | Sets the environment back to `saved`: a variable set since is removed. | `packages/agent-factory/src/base/base-test-kit.ts:75-78` |
| [`until`](#interface-until) | function | ×3 | ×4 |  | `packages/agent-factory/src/base/base-test-kit.ts:108-114` |
| [`caseDigits`](#interface-caseDigits) | constant | ×2 | ×4 | `n` as the last group of an id: 12 digits. | `packages/agent-factory/src/base/base-test-kit.ts:44` |
| [`caseSerial`](#interface-caseSerial) | constant | ×2 | ×7 | The running test's serial, 1 and up; 0 outside a `caseTests` body. | `packages/agent-factory/src/base/base-test-kit.ts:41` |
| [`copyRepoTemplate`](#interface-copyRepoTemplate) | function | ×2 | ×2 | Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,… | `packages/agent-factory/src/base/base-test-kit.ts:183-197` |
| [`FakePiEngine`](#interface-FakePiEngine) | type | ×1 | ×1 | A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir. | `packages/agent-factory/src/base/base-test-kit.ts:211-218` |
| [`RUN`](#interface-RUN) | constant | ×1 | ×4 | Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these… | `packages/agent-factory/src/base/base-test-kit.ts:145` |
| [`caseTests`](#interface-caseTests) | function | ×1 | ×2 | A `test` whose body (after `setup`, when given) runs in a scope of its own. | `packages/agent-factory/src/base/base-test-kit.ts:47-58` |
| [`commitSettings`](#interface-commitSettings) | function | ×1 | ×1 | Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory… | `packages/agent-factory/src/base/base-test-kit.ts:200-208` |
| [`fakePiEngine`](#interface-fakePiEngine) | function | ×1 | ×1 |  | `packages/agent-factory/src/base/base-test-kit.ts:220-230` |
| [`noted`](#interface-noted) | function | ×1 | ×3 | What the played agents and stand-in runners of this test noted of `kind` (`$FAKE_PI_LOG`), oldest first. | `packages/agent-factory/src/base/base-test-kit.ts:148-155` |
| [`assignAgentValues`](#interface-assignAgentValues) | function | ×0 | ×0 | Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo. | `packages/agent-factory/src/base/base-test-kit.ts:161-173` |
| [`expectError`](#interface-expectError) | function | ×0 | ×0 |  | `packages/agent-factory/src/base/base-test-kit.ts:140-142` |
| [`failure`](#interface-failure) | function | ×0 | ×0 | The `FactoryError` `promise` rejects with. | `packages/agent-factory/src/base/base-test-kit.ts:131-138` |
| [`makeCurrentRelease`](#interface-makeCurrentRelease) | function | ×0 | ×0 | Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.… | `packages/agent-factory/src/base/base-test-kit.ts:239-248` |
| [`playQuota`](#interface-playQuota) | function | ×0 | ×0 | Stands in for genai-host's `GET /usage`: answers `answer`, or fails with it; other requests go through. The caller… | `packages/agent-factory/src/base/base-test-kit.ts:117-128` |
| [`prompts`](#interface-prompts) | constant | ×0 | ×0 | The prompts the stand-in task runners got, oldest first. | `packages/agent-factory/src/base/base-test-kit.ts:158` |

<a id="interface-git"></a>

**`git`** · `packages/agent-factory/src/base/base-test-kit.ts:70-72` · function · ×4 files · ×33 uses

```ts
export function git(cwd: string, ...args: string[]): string
```

<a id="interface-GIT_ENV"></a>

**`GIT_ENV`** · `packages/agent-factory/src/base/base-test-kit.ts:61-68` · constant · ×3 files · ×5 uses

```ts
export const GIT_ENV
```

The git identity and config every fixture runs git with.

<a id="interface-removeHome"></a>

**`removeHome`** · `packages/agent-factory/src/base/base-test-kit.ts:81-106` · function · ×3 files · ×3 uses

```ts
export function removeHome(home: string): void
```

Stops every process whose command line holds `home` (a unique temporary directory), then removes it.

<a id="interface-restoreEnv"></a>

**`restoreEnv`** · `packages/agent-factory/src/base/base-test-kit.ts:75-78` · function · ×3 files · ×3 uses

```ts
export function restoreEnv(saved: NodeJS.ProcessEnv): void
```

Sets the environment back to `saved`: a variable set since is removed.

<a id="interface-until"></a>

**`until`** · `packages/agent-factory/src/base/base-test-kit.ts:108-114` · function · ×3 files · ×4 uses

```ts
export async function until(check: () => boolean | Promise<boolean>, timeoutMs = 30_000): Promise<void>
```

<a id="interface-caseDigits"></a>

**`caseDigits`** · `packages/agent-factory/src/base/base-test-kit.ts:44` · constant · ×2 files · ×4 uses

```ts
export const caseDigits
```

`n` as the last group of an id: 12 digits.

<a id="interface-caseSerial"></a>

**`caseSerial`** · `packages/agent-factory/src/base/base-test-kit.ts:41` · constant · ×2 files · ×7 uses

```ts
export const caseSerial
```

The running test's serial, 1 and up; 0 outside a `caseTests` body.

<a id="interface-copyRepoTemplate"></a>

**`copyRepoTemplate`** · `packages/agent-factory/src/base/base-test-kit.ts:183-197` · function · ×2 files · ×2 uses

```ts
export function copyRepoTemplate(repo: string, key: string, build: (template: string) => void): void
```

Makes `repo` as `build` does, which gets an empty repo with `main` unborn. The process's first call per `key` builds,
so a key names the whole content; each repo is a copy of its own. `build` leaves no linked worktree and no absolute
path behind: the copy lies elsewhere.

<a id="interface-FakePiEngine"></a>

**`FakePiEngine`** · `packages/agent-factory/src/base/base-test-kit.ts:211-218` · type · ×1 files · ×1 uses

```ts
export type FakePiEngine
```

A Pi engine on harness-bridge's fake native Pi, its agent and state dirs under a test's own dir.

<a id="interface-RUN"></a>

**`RUN`** · `packages/agent-factory/src/base/base-test-kit.ts:145` · constant · ×1 files · ×4 uses

```ts
export const RUN
```

Part of every fixed id and session id of the tests: a concurrent test run (another worktree) never matches these runners.

<a id="interface-caseTests"></a>

**`caseTests`** · `packages/agent-factory/src/base/base-test-kit.ts:47-58` · function · ×1 files · ×2 uses

```ts
export function caseTests(setup?: () => void | Promise<void>): (name: string, body: () => unknown, timeoutMs?: number) => void
```

A `test` whose body (after `setup`, when given) runs in a scope of its own.

<a id="interface-commitSettings"></a>

**`commitSettings`** · `packages/agent-factory/src/base/base-test-kit.ts:200-208` · function · ×1 files · ×1 uses

```ts
export function commitSettings(repo: string, settings: StoredSettings): void
```

Commits `settings` as the whole `settings` section of `factory.yaml` on `repo`'s checked-out `main`, where the factory reads it.

<a id="interface-fakePiEngine"></a>

**`fakePiEngine`** · `packages/agent-factory/src/base/base-test-kit.ts:220-230` · function · ×1 files · ×1 uses

```ts
export function fakePiEngine(dir: string): FakePiEngine
```

<a id="interface-noted"></a>

**`noted`** · `packages/agent-factory/src/base/base-test-kit.ts:148-155` · function · ×1 files · ×3 uses

```ts
export function noted<T = unknown>(kind: string): T[]
```

What the played agents and stand-in runners of this test noted of `kind` (`$FAKE_PI_LOG`), oldest first.

<a id="interface-assignAgentValues"></a>

**`assignAgentValues`** · `packages/agent-factory/src/base/base-test-kit.ts:161-173` · function · ×0 files · ×0 uses

```ts
export function assignAgentValues(values: Record<string, string>): () => void
```

Gives a pi extension in this process `values` as its agent values (an assignment file); returns the undo.

<a id="interface-expectError"></a>

**`expectError`** · `packages/agent-factory/src/base/base-test-kit.ts:140-142` · function · ×0 files · ×0 uses

```ts
export async function expectError(promise: Promise<unknown>, code: FactoryError["code"]): Promise<void>
```

<a id="interface-failure"></a>

**`failure`** · `packages/agent-factory/src/base/base-test-kit.ts:131-138` · function · ×0 files · ×0 uses

```ts
export async function failure(promise: Promise<unknown>): Promise<FactoryError>
```

The `FactoryError` `promise` rejects with.

<a id="interface-makeCurrentRelease"></a>

**`makeCurrentRelease`** · `packages/agent-factory/src/base/base-test-kit.ts:239-248` · function · ×0 files · ×0 uses

```ts
export function makeCurrentRelease(commit: string): string
```

Makes the release `commit` (40 hex) in the case's factory home and points `current` at it; answers its factory root.
Its package is a copy, free to be broken by a test; the packages it depends on are the checkout's own.

<a id="interface-playQuota"></a>

**`playQuota`** · `packages/agent-factory/src/base/base-test-kit.ts:117-128` · function · ×0 files · ×0 uses

```ts
export function playQuota(answer: object | Error)
```

Stands in for genai-host's `GET /usage`: answers `answer`, or fails with it; other requests go through. The caller restores it.

<a id="interface-prompts"></a>

**`prompts`** · `packages/agent-factory/src/base/base-test-kit.ts:158` · constant · ×0 files · ×0 uses

```ts
export const prompts
```

The prompts the stand-in task runners got, oldest first.
