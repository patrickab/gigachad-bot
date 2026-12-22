# `packages/agent-factory/src/pi/scout-tool.ts`

The `scout` tool for supervisor sessions and factory agents: `scouts.start` with the caller's choice to wait. Refused…

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutTracker`](#interface-ScoutTracker) | interface | ×3 | ×3 |  | `packages/agent-factory/src/pi/scout-tool.ts:53-62` |
| [`createScoutTracker`](#interface-createScoutTracker) | function | ×3 | ×4 |  | `packages/agent-factory/src/pi/scout-tool.ts:79-144` |
| [`registerScoutTool`](#interface-registerScoutTool) | function | ×2 | ×3 | Registers `scout`; answers the tracker the extension holds the turn end with. `isReview`: a factory agent's scout… | `packages/agent-factory/src/pi/scout-tool.ts:181-205` |
| [`REVIEW_SCOUT`](#interface-REVIEW_SCOUT) | constant | ×1 | ×5 | A factory agent's scout: it always waits and explores the agent's own folder (its pi-slot or thread workspace). | `packages/agent-factory/src/pi/scout-tool.ts:152-164` |
| [`reviewScoutCall`](#interface-reviewScoutCall) | function | ×1 | ×1 | A factory agent's `scout` call through `tracker`: it waits, and a report that is late is given up. | `packages/agent-factory/src/pi/scout-tool.ts:170-175` |
| [`SCOUT_REPORT_TYPE`](#interface-SCOUT_REPORT_TYPE) | constant | ×0 | ×0 | The custom message that carries a scout's report to a coder. | `packages/agent-factory/src/pi/scout-tool.ts:23` |
| [`SCOUT_TOOL_DESCRIPTION`](#interface-SCOUT_TOOL_DESCRIPTION) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:25-32` |
| [`SCOUT_TOOL_NAME`](#interface-SCOUT_TOOL_NAME) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:21` |
| [`ScoutCaller`](#interface-ScoutCaller) | type | ×0 | ×0 | Who calls `scout`: the cwd the scout explores and the session its notices and joins are recorded for. | `packages/agent-factory/src/pi/scout-tool.ts:41` |
| [`ScoutReportDraft`](#interface-ScoutReportDraft) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:64` |
| [`ScoutToolOptions`](#interface-ScoutToolOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:46-51` |
| [`scoutEnded`](#interface-scoutEnded) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:66-68` |
| [`scoutReportText`](#interface-scoutReportText) | function | ×0 | ×0 | `factory: scout &lt;id> reported` (or how it ended) and its card's text. | `packages/agent-factory/src/pi/scout-tool.ts:71-74` |

<a id="interface-ScoutTracker"></a>

**`ScoutTracker`** · `packages/agent-factory/src/pi/scout-tool.ts:53-62` · interface · ×3 files · ×3 uses

```ts
export interface ScoutTracker
```

<a id="interface-createScoutTracker"></a>

**`createScoutTracker`** · `packages/agent-factory/src/pi/scout-tool.ts:79-144` · function · ×3 files · ×4 uses

```ts
export function createScoutTracker(options: ScoutToolOptions): ScoutTracker
```

<a id="interface-registerScoutTool"></a>

**`registerScoutTool`** · `packages/agent-factory/src/pi/scout-tool.ts:181-205` · function · ×2 files · ×3 uses

```ts
export function registerScoutTool(pi: ExtensionAPI, tracker: ScoutTracker, isReview = false): void
```

Registers `scout`; answers the tracker the extension holds the turn end with.
`isReview`: a factory agent's scout (`REVIEW_SCOUT`).

<a id="interface-REVIEW_SCOUT"></a>

**`REVIEW_SCOUT`** · `packages/agent-factory/src/pi/scout-tool.ts:152-164` · constant · ×1 files · ×5 uses

```ts
export const REVIEW_SCOUT
```

A factory agent's scout: it always waits and explores the agent's own folder (its pi-slot or thread workspace).

<a id="interface-reviewScoutCall"></a>

**`reviewScoutCall`** · `packages/agent-factory/src/pi/scout-tool.ts:170-175` · function · ×1 files · ×1 uses

```ts
export async function reviewScoutCall(tracker: ScoutTracker, params: unknown, signal: AbortSignal | undefined, caller: ScoutCaller): Promise<ScoutCallAnswer>
```

A factory agent's `scout` call through `tracker`: it waits, and a report that is late is given up.

<a id="interface-SCOUT_REPORT_TYPE"></a>

**`SCOUT_REPORT_TYPE`** · `packages/agent-factory/src/pi/scout-tool.ts:23` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_REPORT_TYPE
```

The custom message that carries a scout's report to a coder.

<a id="interface-SCOUT_TOOL_DESCRIPTION"></a>

**`SCOUT_TOOL_DESCRIPTION`** · `packages/agent-factory/src/pi/scout-tool.ts:25-32` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_TOOL_DESCRIPTION
```

<a id="interface-SCOUT_TOOL_NAME"></a>

**`SCOUT_TOOL_NAME`** · `packages/agent-factory/src/pi/scout-tool.ts:21` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_TOOL_NAME
```

<a id="interface-ScoutCaller"></a>

**`ScoutCaller`** · `packages/agent-factory/src/pi/scout-tool.ts:41` · type · ×0 files · ×0 uses

```ts
export type ScoutCaller
```

Who calls `scout`: the cwd the scout explores and the session its notices and joins are recorded for.

<a id="interface-ScoutReportDraft"></a>

**`ScoutReportDraft`** · `packages/agent-factory/src/pi/scout-tool.ts:64` · type · ×0 files · ×0 uses

```ts
export type ScoutReportDraft
```

<a id="interface-ScoutToolOptions"></a>

**`ScoutToolOptions`** · `packages/agent-factory/src/pi/scout-tool.ts:46-51` · interface · ×0 files · ×0 uses

```ts
export interface ScoutToolOptions
```

<a id="interface-scoutEnded"></a>

**`scoutEnded`** · `packages/agent-factory/src/pi/scout-tool.ts:66-68` · function · ×0 files · ×0 uses

```ts
export function scoutEnded(scout: ScoutView): boolean
```

<a id="interface-scoutReportText"></a>

**`scoutReportText`** · `packages/agent-factory/src/pi/scout-tool.ts:71-74` · function · ×0 files · ×0 uses

```ts
export function scoutReportText(scout: ScoutView): string
```

`factory: scout <id> reported` (or how it ended) and its card's text.
