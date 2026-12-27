# `packages/agent-factory/src/actions/scout-tool.ts`

The `scout` tool for supervisor sessions and factory agents: `scouts.start` with the caller's choice to wait.

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/factory-call.ts`](factory-call.ts.md)
- [`packages/agent-factory/src/agents/scout-params.ts`](../agents/scout-params.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](../pi/index.ts.md)
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](../pi/register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](../pi/scout-tool.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutTracker`](#interface-ScoutTracker) | interface | ×5 | ×5 |  | `packages/agent-factory/src/actions/scout-tool.ts:59-68` |
| [`createScoutTracker`](#interface-createScoutTracker) | function | ×2 | ×2 |  | `packages/agent-factory/src/actions/scout-tool.ts:85-150` |
| [`REVIEW_SCOUT`](#interface-REVIEW_SCOUT) | constant | ×1 | ×5 | A factory agent's scout: it always waits and explores the agent's own folder. | `packages/agent-factory/src/actions/scout-tool.ts:153-164` |
| [`reviewScoutCall`](#interface-reviewScoutCall) | function | ×1 | ×1 | A factory agent's `scout` call through `tracker`: it waits, and a report that is late is given up. | `packages/agent-factory/src/actions/scout-tool.ts:170-175` |
| [`SCOUT_REPORT_TYPE`](#interface-SCOUT_REPORT_TYPE) | constant | ×0 | ×0 | The custom message that carries a scout's report to a coder. | `packages/agent-factory/src/actions/scout-tool.ts:22` |
| [`ScoutCaller`](#interface-ScoutCaller) | type | ×0 | ×0 | Who calls `scout`: the cwd the scout explores and the session its notices and joins are recorded for. | `packages/agent-factory/src/actions/scout-tool.ts:42` |
| [`ScoutContext`](#interface-ScoutContext) | type | ×0 | ×0 | What `scout` reads of a session's context. | `packages/agent-factory/src/actions/scout-tool.ts:44` |
| [`ScoutReportDraft`](#interface-ScoutReportDraft) | type | ×0 | ×0 |  | `packages/agent-factory/src/actions/scout-tool.ts:70` |
| [`ScoutToolOptions`](#interface-ScoutToolOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/actions/scout-tool.ts:52-57` |
| [`scoutEnded`](#interface-scoutEnded) | function | ×0 | ×0 |  | `packages/agent-factory/src/actions/scout-tool.ts:72-74` |
| [`scoutReportText`](#interface-scoutReportText) | function | ×0 | ×0 | `factory: scout &lt;id> reported` (or how it ended) and its card's text. | `packages/agent-factory/src/actions/scout-tool.ts:77-80` |

<a id="interface-ScoutTracker"></a>

**`ScoutTracker`** · `packages/agent-factory/src/actions/scout-tool.ts:59-68` · interface · ×5 files · ×5 uses

```ts
export interface ScoutTracker
```

<a id="interface-createScoutTracker"></a>

**`createScoutTracker`** · `packages/agent-factory/src/actions/scout-tool.ts:85-150` · function · ×2 files · ×2 uses

```ts
export function createScoutTracker(options: ScoutToolOptions): ScoutTracker
```

<a id="interface-REVIEW_SCOUT"></a>

**`REVIEW_SCOUT`** · `packages/agent-factory/src/actions/scout-tool.ts:153-164` · constant · ×1 files · ×5 uses

```ts
export const REVIEW_SCOUT
```

A factory agent's scout: it always waits and explores the agent's own folder.

<a id="interface-reviewScoutCall"></a>

**`reviewScoutCall`** · `packages/agent-factory/src/actions/scout-tool.ts:170-175` · function · ×1 files · ×1 uses

```ts
export async function reviewScoutCall(tracker: ScoutTracker, params: unknown, signal: AbortSignal | undefined, caller: ScoutCaller): Promise<ScoutCallAnswer>
```

A factory agent's `scout` call through `tracker`: it waits, and a report that is late is given up.

<a id="interface-SCOUT_REPORT_TYPE"></a>

**`SCOUT_REPORT_TYPE`** · `packages/agent-factory/src/actions/scout-tool.ts:22` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_REPORT_TYPE
```

The custom message that carries a scout's report to a coder.

<a id="interface-ScoutCaller"></a>

**`ScoutCaller`** · `packages/agent-factory/src/actions/scout-tool.ts:42` · type · ×0 files · ×0 uses

```ts
export type ScoutCaller
```

Who calls `scout`: the cwd the scout explores and the session its notices and joins are recorded for.

<a id="interface-ScoutContext"></a>

**`ScoutContext`** · `packages/agent-factory/src/actions/scout-tool.ts:44` · type · ×0 files · ×0 uses

```ts
export type ScoutContext
```

What `scout` reads of a session's context.

<a id="interface-ScoutReportDraft"></a>

**`ScoutReportDraft`** · `packages/agent-factory/src/actions/scout-tool.ts:70` · type · ×0 files · ×0 uses

```ts
export type ScoutReportDraft
```

<a id="interface-ScoutToolOptions"></a>

**`ScoutToolOptions`** · `packages/agent-factory/src/actions/scout-tool.ts:52-57` · interface · ×0 files · ×0 uses

```ts
export interface ScoutToolOptions
```

<a id="interface-scoutEnded"></a>

**`scoutEnded`** · `packages/agent-factory/src/actions/scout-tool.ts:72-74` · function · ×0 files · ×0 uses

```ts
export function scoutEnded(scout: ScoutView): boolean
```

<a id="interface-scoutReportText"></a>

**`scoutReportText`** · `packages/agent-factory/src/actions/scout-tool.ts:77-80` · function · ×0 files · ×0 uses

```ts
export function scoutReportText(scout: ScoutView): string
```

`factory: scout <id> reported` (or how it ended) and its card's text.
