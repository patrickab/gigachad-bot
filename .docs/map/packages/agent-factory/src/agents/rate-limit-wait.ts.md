# `packages/agent-factory/src/agents/rate-limit-wait.ts`

The wait before an agent's rerun after the provider's rate limit, for the two places that rerun one: the role children…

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
| [`rateLimitWait`](#interface-rateLimitWait) | function | ×2 | ×2 | The wait before the next run of an agent on `model` (provider/id) that hit a rate limit; null: its retries are used up. | `packages/agent-factory/src/agents/rate-limit-wait.ts:59-76` |
| [`waitForQuota`](#interface-waitForQuota) | function | ×2 | ×2 | Sleeps through `wait`, or until `model` has quota again or can go on by paid credit before the reset; answers false… | `packages/agent-factory/src/agents/rate-limit-wait.ts:89-98` |
| [`CANCEL_POLL_MS`](#interface-CANCEL_POLL_MS) | constant | ×1 | ×1 | How often a wait looks for a cancel. | `packages/agent-factory/src/agents/rate-limit-wait.ts:25` |
| [`forgetWait`](#interface-forgetWait) | constant | ×1 | ×2 | Forgets the noted wait of `session`: one that was cut short says nothing about a later run of it. | `packages/agent-factory/src/agents/rate-limit-wait.ts:127` |
| [`noteWait`](#interface-noteWait) | constant | ×1 | ×2 | Notes until when the agent of `session` waits; a later wait replaces it. | `packages/agent-factory/src/agents/rate-limit-wait.ts:124` |
| [`notedWaitEnd`](#interface-notedWaitEnd) | function | ×1 | ×1 | When the last noted wait of `session` ends or ended, in ms; null: it never waited. | `packages/agent-factory/src/agents/rate-limit-wait.ts:130-133` |
| [`timeText`](#interface-timeText) | constant | ×1 | ×1 | A time as a person on this machine reads it: `2026-12-27 14:05 CET`. | `packages/agent-factory/src/agents/rate-limit-wait.ts:136-137` |
| [`waitUnlessCancelled`](#interface-waitUnlessCancelled) | function | ×1 | ×1 | Sleeps until `until`, ending within a second once `cancelled()`; answers whether it slept to the end. | `packages/agent-factory/src/agents/rate-limit-wait.ts:79-86` |
| [`GENAI_HOST_URLS`](#interface-GENAI_HOST_URLS) | constant | ×0 | ×0 | genai-host of production, then of development: copies of `deploy/addresses.json`, which a factory release lacks. | `packages/agent-factory/src/agents/rate-limit-wait.ts:29` |
| [`RATE_LIMIT_RETRIES`](#interface-RATE_LIMIT_RETRIES) | constant | ×0 | ×0 | Growing waits in a row; the n-th is `firstWaitMs() * 2 ** n`: about 31 minutes in all. | `packages/agent-factory/src/agents/rate-limit-wait.ts:22` |
| [`RateLimitWait`](#interface-RateLimitWait) | interface | ×0 | ×0 |  | `packages/agent-factory/src/agents/rate-limit-wait.ts:45-53` |

<a id="interface-rateLimitWait"></a>

**`rateLimitWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:59-76` · function · ×2 files · ×2 uses

```ts
export async function rateLimitWait(model: string, retriesUsed: number): Promise<RateLimitWait | null>
```

The wait before the next run of an agent on `model` (provider/id) that hit a rate limit; null: its retries are used up.

<a id="interface-waitForQuota"></a>

**`waitForQuota`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:89-98` · function · ×2 files · ×2 uses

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

**`forgetWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:127` · constant · ×1 files · ×2 uses

```ts
export const forgetWait
```

Forgets the noted wait of `session`: one that was cut short says nothing about a later run of it.

<a id="interface-noteWait"></a>

**`noteWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:124` · constant · ×1 files · ×2 uses

```ts
export const noteWait
```

Notes until when the agent of `session` waits; a later wait replaces it.

<a id="interface-notedWaitEnd"></a>

**`notedWaitEnd`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:130-133` · function · ×1 files · ×1 uses

```ts
export async function notedWaitEnd(session: AgentSession): Promise<number | null>
```

When the last noted wait of `session` ends or ended, in ms; null: it never waited.

<a id="interface-timeText"></a>

**`timeText`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:136-137` · constant · ×1 files · ×1 uses

```ts
export const timeText
```

A time as a person on this machine reads it: `2026-12-27 14:05 CET`.

<a id="interface-waitUnlessCancelled"></a>

**`waitUnlessCancelled`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:79-86` · function · ×1 files · ×1 uses

```ts
export async function waitUnlessCancelled(until: Date, cancelled: () => boolean): Promise<boolean>
```

Sleeps until `until`, ending within a second once `cancelled()`; answers whether it slept to the end.

<a id="interface-GENAI_HOST_URLS"></a>

**`GENAI_HOST_URLS`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:29` · constant · ×0 files · ×0 uses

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

**`RateLimitWait`** · `packages/agent-factory/src/agents/rate-limit-wait.ts:45-53` · interface · ×0 files · ×0 uses

```ts
export interface RateLimitWait
```
