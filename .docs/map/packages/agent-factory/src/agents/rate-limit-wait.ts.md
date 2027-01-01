# `packages/agent-factory/src/agents/rate-limit-wait.ts`

Decides how long an agent waits before running again after a model provider's rate limit, and does the waiting.

A used-up subscription limit is waited out until it resets or until the model has quota or paid credit again; any other rate limit gets a growing wait with a limited number of retries. Both places that rerun an agent use it: the role children and a task's coder.

Consumes:
- genai-host's `GET /usage` and `GET /usage/credit` with its token file, its production address first, then development; `GIGACHAD_GENAI_HOST_URL` names another
- `FACTORY_RATE_LIMIT_WAIT_MS`, which replaces the base wait of one minute

Provides:
- The next wait for a model, or null when the retries are used up
- A cancellable sleep that checks for the cancel every second
- A noted end of a child's wait, which views read so that a waiting agent does not look hung
- The one short message a rerun sends, for role children and coders alike, to a thread that already holds the agent's message

Invariants:
- A wait for a reset uses up no retry; growing waits stop after 5, about 31 minutes in all
- No wait is shorter than the first growing one, so a limit hit right after its reset does not loop without a pause
- An unreadable quota never fails a run: it falls back to the growing wait

State:
- `<session dir>/<session id>.waits-until`, the noted end of the last wait; the wait itself lives in the waiting process, so one that dies leaves its work interrupted

Facts:
- A used-up limit without a reset ahead counts as not used up, also in the check that ends a wait early
- Mistral's `api` window (pay-as-you-go budget) is ignored: agents draw on the subscription
- A limit with a model label applies only to matching model ids; a label without a version covers every version
- The default addresses are copies of `deploy/addresses.json`, which a factory release lacks
- Waiting agents look at different random moments so they do not all start again at once

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](thread-launch.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RATE_LIMIT_RERUN_MESSAGE`](#interface-RATE_LIMIT_RERUN_MESSAGE) | constant | ×2 | ×4 | What a rerun sends to the thread that already holds the agent's message. | `packages/agent-factory/src/agents/rate-limit-wait.ts:27` |
| [`rateLimitWait`](#interface-rateLimitWait) | function | ×2 | ×2 | The wait before the next run of an agent on `model` (provider/id) that hit a rate limit; null: its retries are used up. | `packages/agent-factory/src/agents/rate-limit-wait.ts:61-78` |
| [`waitForQuota`](#interface-waitForQuota) | function | ×2 | ×2 | Sleeps through `wait`, or until `model` has quota again or can go on by paid credit before the reset; answers false… | `packages/agent-factory/src/agents/rate-limit-wait.ts:91-100` |
| [`CANCEL_POLL_MS`](#interface-CANCEL_POLL_MS) | constant | ×1 | ×1 | How often a wait looks for a cancel. | `packages/agent-factory/src/agents/rate-limit-wait.ts:25` |
| [`forgetWait`](#interface-forgetWait) | constant | ×1 | ×2 | Forgets the noted wait of `session`: one that was cut short says nothing about a later run of it. | `packages/agent-factory/src/agents/rate-limit-wait.ts:129` |
| [`noteWait`](#interface-noteWait) | constant | ×1 | ×2 | Notes until when the agent of `session` waits; a later wait replaces it. | `packages/agent-factory/src/agents/rate-limit-wait.ts:126` |
| [`notedWaitEnd`](#interface-notedWaitEnd) | function | ×1 | ×1 | When the last noted wait of `session` ends or ended, in ms; null: it never waited. | `packages/agent-factory/src/agents/rate-limit-wait.ts:132-135` |
| [`timeText`](#interface-timeText) | constant | ×1 | ×1 | A time as a person on this machine reads it: `2026-12-27 14:05 CET`. | `packages/agent-factory/src/agents/rate-limit-wait.ts:138-139` |
| [`waitUnlessCancelled`](#interface-waitUnlessCancelled) | function | ×1 | ×1 | Sleeps until `until`, ending within a second once `cancelled()`; answers whether it slept to the end. | `packages/agent-factory/src/agents/rate-limit-wait.ts:81-88` |
| [`GENAI_HOST_URLS`](#interface-GENAI_HOST_URLS) | constant | ×0 | ×0 | genai-host of production, then of development: copies of `deploy/addresses.json`, which a factory release lacks. | `packages/agent-factory/src/agents/rate-limit-wait.ts:31` |
| [`RATE_LIMIT_RETRIES`](#interface-RATE_LIMIT_RETRIES) | constant | ×0 | ×0 | Growing waits in a row; the n-th is `firstWaitMs() * 2 ** n`: about 31 minutes in all. | `packages/agent-factory/src/agents/rate-limit-wait.ts:22` |
| [`RateLimitWait`](#interface-RateLimitWait) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/rate-limit-wait.ts:47-55` |

<a id="interface-RATE_LIMIT_RERUN_MESSAGE"></a>

**`RATE_LIMIT_RERUN_MESSAGE`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:27` · constant · ×2 files · ×4 uses

```ts
export const RATE_LIMIT_RERUN_MESSAGE
```

What a rerun sends to the thread that already holds the agent's message.

<a id="interface-rateLimitWait"></a>

**`rateLimitWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:61-78` · function · ×2 files · ×2 uses

```ts
export async function rateLimitWait(model: string, retriesUsed: number): Promise<RateLimitWait | null>
```

The wait before the next run of an agent on `model` (provider/id) that hit a rate limit; null: its retries are used up.

<a id="interface-waitForQuota"></a>

**`waitForQuota`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:91-100` · function · ×2 files · ×2 uses

```ts
export async function waitForQuota(wait: RateLimitWait, model: string, cancelled: () => boolean): Promise<boolean>
```

Sleeps through `wait`, or until `model` has quota again or can go on by paid credit before the reset; answers false once `cancelled()`.

<a id="interface-CANCEL_POLL_MS"></a>

**`CANCEL_POLL_MS`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:25` · constant · ×1 files · ×1 uses

```ts
export const CANCEL_POLL_MS
```

How often a wait looks for a cancel.

<a id="interface-forgetWait"></a>

**`forgetWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:129` · constant · ×1 files · ×2 uses

```ts
export const forgetWait
```

Forgets the noted wait of `session`: one that was cut short says nothing about a later run of it.

<a id="interface-noteWait"></a>

**`noteWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:126` · constant · ×1 files · ×2 uses

```ts
export const noteWait
```

Notes until when the agent of `session` waits; a later wait replaces it.

<a id="interface-notedWaitEnd"></a>

**`notedWaitEnd`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:132-135` · function · ×1 files · ×1 uses

```ts
export async function notedWaitEnd(session: AgentSession): Promise<number | null>
```

When the last noted wait of `session` ends or ended, in ms; null: it never waited.

<a id="interface-timeText"></a>

**`timeText`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:138-139` · constant · ×1 files · ×1 uses

```ts
export const timeText
```

A time as a person on this machine reads it: `2026-12-27 14:05 CET`.

<a id="interface-waitUnlessCancelled"></a>

**`waitUnlessCancelled`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:81-88` · function · ×1 files · ×1 uses

```ts
export async function waitUnlessCancelled(until: Date, cancelled: () => boolean): Promise<boolean>
```

Sleeps until `until`, ending within a second once `cancelled()`; answers whether it slept to the end.

<a id="interface-GENAI_HOST_URLS"></a>

**`GENAI_HOST_URLS`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:31` · constant · ×0 files · ×0 uses

```ts
export const GENAI_HOST_URLS
```

genai-host of production, then of development: copies of `deploy/addresses.json`, which a factory release lacks.

<a id="interface-RATE_LIMIT_RETRIES"></a>

**`RATE_LIMIT_RETRIES`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:22` · constant · ×0 files · ×0 uses

```ts
export const RATE_LIMIT_RETRIES
```

Growing waits in a row; the n-th is `firstWaitMs() * 2 ** n`: about 31 minutes in all.

<a id="interface-RateLimitWait"></a>

**`RateLimitWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:47-55` · interface · ×0 files · ×0 uses

```ts
export interface RateLimitWait
```
