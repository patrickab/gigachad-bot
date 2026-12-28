# `packages/agent-factory/src/agents/explainers.ts`

Starts and reports the background job that lets explainer agents work through a repository's reported findings.

Consumes:
- The explainer queue, the findings log of the repository and the scout runner, which runs each agent as a scout of type explainer

Provides:
- The explainer's state and clean-up requests per repository
- The agent's answer to a run: the scout's report text, or an error when it ended without one

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/explainer-queue.ts`](explainer-queue.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/thread-record.ts`](../base/thread-record.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-explainers.ts`](../actions/actions-explainers.ts.md)
- [`packages/agent-factory/src/agents/explainer-runner.ts`](explainer-runner.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`wakeExplainers`](#interface-wakeExplainers) | function | ×3 | ×3 | Starts the explainer of `repo` (a primary checkout) where it has work and does not run; without `repo` that of every… | `packages/agent-factory/src/agents/explainers.ts:104-111` |
| [`cleanUpFindings`](#interface-cleanUpFindings) | function | ×1 | ×1 | Requests a clean-up of all findings of `repo` (a primary checkout) and starts its explainer; `refused` while one is… | `packages/agent-factory/src/agents/explainers.ts:136-152` |
| [`explainerJob`](#interface-explainerJob) | constant | ×1 | ×2 |  | `packages/agent-factory/src/agents/explainers.ts:47-55` |
| [`explainerState`](#interface-explainerState) | function | ×1 | ×1 | The state of the explainer of the repository with the primary checkout `repo`. | `packages/agent-factory/src/agents/explainers.ts:77-95` |
| [`readCheckout`](#interface-readCheckout) | function | ×1 | ×1 | The primary checkout the explainer in `dir` was last woken for. | `packages/agent-factory/src/agents/explainers.ts:43-45` |
| [`scoutExplainer`](#interface-scoutExplainer) | function | ×1 | ×1 | The explainer of the repository with the primary checkout `repo`: a scout there per run. | `packages/agent-factory/src/agents/explainers.ts:58-74` |
| [`WokenExplainers`](#interface-WokenExplainers) | type | ×0 | ×0 |  | `packages/agent-factory/src/agents/explainers.ts:33` |

<a id="interface-wakeExplainers"></a>

**`wakeExplainers`** · `packages/agent-factory/src/agents/explainers.ts:104-111` · function · ×3 files · ×3 uses

```ts
export async function wakeExplainers(repo?: string, env: RunnerEnv = process.env): Promise<WokenExplainers>
```

Starts the explainer of `repo` (a primary checkout) where it has work and does not run; without `repo` that of every repository woken before.

<a id="interface-cleanUpFindings"></a>

**`cleanUpFindings`** · `packages/agent-factory/src/agents/explainers.ts:136-152` · function · ×1 files · ×1 uses

```ts
export async function cleanUpFindings(repo: string, env: RunnerEnv = process.env): Promise<ExplainerState>
```

Requests a clean-up of all findings of `repo` (a primary checkout) and starts its explainer; `refused` while one is unfinished.

<a id="interface-explainerJob"></a>

**`explainerJob`** · `packages/agent-factory/src/agents/explainers.ts:47-55` · constant · ×1 files · ×2 uses

```ts
export const explainerJob: JobKind<QueueRecord>
```

<a id="interface-explainerState"></a>

**`explainerState`** · `packages/agent-factory/src/agents/explainers.ts:77-95` · function · ×1 files · ×1 uses

```ts
export async function explainerState(repo: string): Promise<ExplainerState>
```

The state of the explainer of the repository with the primary checkout `repo`.

<a id="interface-readCheckout"></a>

**`readCheckout`** · `packages/agent-factory/src/agents/explainers.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function readCheckout(dir: string): Promise<string>
```

The primary checkout the explainer in `dir` was last woken for.

<a id="interface-scoutExplainer"></a>

**`scoutExplainer`** · `packages/agent-factory/src/agents/explainers.ts:58-74` · function · ×1 files · ×1 uses

```ts
export function scoutExplainer(repo: string): ExplainerAgent
```

The explainer of the repository with the primary checkout `repo`: a scout there per run.

<a id="interface-WokenExplainers"></a>

**`WokenExplainers`** · `packages/agent-factory/src/agents/explainers.ts:33` · type · ×0 files · ×0 uses

```ts
export type WokenExplainers
```
