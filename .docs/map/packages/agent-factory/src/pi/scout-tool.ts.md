# `packages/agent-factory/src/pi/scout-tool.ts`

The tool that sends a scout to answer a question about the code, and tracks the report owed to the caller

A scout is a read-only agent that explores a repository for another agent, so the caller need not fill its own context with the reading. The tool starts one and either waits for the report or lets it follow. Its tracker makes sure each report arrives once, by the waiting call, before a coder's turn ends, or as a factory notice, which goes only to the session that started the scout, not to a supervisor that joined it.

Consumes:
- The core's scout actions and the claim of a report notice, through the CLI child
- The core's own wait for a scout, with its 15-minute limit
- From its session: whether it is a coder's and whether its turn end waits for scouts

Provides:
- The `scout` tool for supervisor sessions, and a variant for factory agents that always waits
- The reports a coder is owed, which hold its turn end until every one of its scouts ended
- The scouts a call is waiting for, which the notifier leaves alone

Invariants:
- A report is delivered once: a supervisor's waiting call and the notifier claim the same key in the core
- The wait passes no session to the core: with one, the core's action claims the report itself and this tool takes that for a delivery by the notifier
- A supervisor's waiting call claims the notice only of a scout its own session started; a joined scout's notice stays due to its starter
- A scout starts no scout
- An aborted call or a stopped turn end leaves no waiting child process behind

State:
- In memory per tracker: the scouts owed to the coder and those a call waits for

Facts:
- A wait is one CLI process for its whole length; a held turn end runs one per scout it is owed, side by side, so reports keep the order in which the scouts ended
- An abort during the child's startup kills it without an answer: the scout is then read once more, so an abort is never taken for a scout whose record is gone
- A waiting call gives up after 15 minutes; the report still follows to a coder and to the supervisor that started the scout, a factory agent is told to go on without it. A held turn end waits again
- A waiting call whose report the notifier already claimed answers only that it was delivered there
- The schema is read from the checkout's CLI in a blocking child process at registration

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
- [`packages/agent-factory/src/pi/register-factory-tool.ts`](register-factory-tool.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutTracker`](#interface-ScoutTracker) | interface | ×3 | ×3 |  | `packages/agent-factory/src/pi/scout-tool.ts:68-77` |
| [`createScoutTracker`](#interface-createScoutTracker) | function | ×3 | ×4 |  | `packages/agent-factory/src/pi/scout-tool.ts:94-159` |
| [`registerScoutTool`](#interface-registerScoutTool) | function | ×2 | ×3 | Registers `scout`; answers the tracker the extension holds the turn end with. `isReview`: a factory agent's scout… | `packages/agent-factory/src/pi/scout-tool.ts:196-220` |
| [`REVIEW_SCOUT`](#interface-REVIEW_SCOUT) | constant | ×1 | ×5 | A factory agent's scout: it always waits and explores the agent's own folder (its pi-slot or thread workspace). | `packages/agent-factory/src/pi/scout-tool.ts:167-179` |
| [`reviewScoutCall`](#interface-reviewScoutCall) | function | ×1 | ×1 | A factory agent's `scout` call through `tracker`: it waits, and a report that is late is given up. | `packages/agent-factory/src/pi/scout-tool.ts:185-190` |
| [`SCOUT_REPORT_TYPE`](#interface-SCOUT_REPORT_TYPE) | constant | ×0 | ×0 | The custom message that carries a scout's report to a coder. | `packages/agent-factory/src/pi/scout-tool.ts:24` |
| [`SCOUT_TOOL_DESCRIPTION`](#interface-SCOUT_TOOL_DESCRIPTION) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:26-33` |
| [`SCOUT_TOOL_NAME`](#interface-SCOUT_TOOL_NAME) | constant | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:22` |
| [`ScoutCaller`](#interface-ScoutCaller) | type | ×0 | ×0 | Who calls `scout`: the cwd the scout explores and the session its notices and joins are recorded for. | `packages/agent-factory/src/pi/scout-tool.ts:53` |
| [`ScoutReportDraft`](#interface-ScoutReportDraft) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:79` |
| [`ScoutToolOptions`](#interface-ScoutToolOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:61-66` |
| [`scoutEnded`](#interface-scoutEnded) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/scout-tool.ts:81-83` |
| [`scoutReportText`](#interface-scoutReportText) | function | ×0 | ×0 | `factory: scout &lt;id> reported` (or how it ended) and its card's text. | `packages/agent-factory/src/pi/scout-tool.ts:86-89` |

<a id="interface-ScoutTracker"></a>

**`ScoutTracker`** · `packages/agent-factory/src/pi/scout-tool.ts:68-77` · interface · ×3 files · ×3 uses

```ts
export interface ScoutTracker
```

<a id="interface-createScoutTracker"></a>

**`createScoutTracker`** · `packages/agent-factory/src/pi/scout-tool.ts:94-159` · function · ×3 files · ×4 uses

```ts
export function createScoutTracker(options: ScoutToolOptions): ScoutTracker
```

<a id="interface-registerScoutTool"></a>

**`registerScoutTool`** · `packages/agent-factory/src/pi/scout-tool.ts:196-220` · function · ×2 files · ×3 uses

```ts
export function registerScoutTool(pi: ExtensionAPI, tracker: ScoutTracker, isReview = false): void
```

Registers `scout`; answers the tracker the extension holds the turn end with.
`isReview`: a factory agent's scout (`REVIEW_SCOUT`).

<a id="interface-REVIEW_SCOUT"></a>

**`REVIEW_SCOUT`** · `packages/agent-factory/src/pi/scout-tool.ts:167-179` · constant · ×1 files · ×5 uses

```ts
export const REVIEW_SCOUT
```

A factory agent's scout: it always waits and explores the agent's own folder (its pi-slot or thread workspace).

<a id="interface-reviewScoutCall"></a>

**`reviewScoutCall`** · `packages/agent-factory/src/pi/scout-tool.ts:185-190` · function · ×1 files · ×1 uses

```ts
export async function reviewScoutCall(tracker: ScoutTracker, params: unknown, signal: AbortSignal | undefined, caller: ScoutCaller): Promise<ScoutCallAnswer>
```

A factory agent's `scout` call through `tracker`: it waits, and a report that is late is given up.

<a id="interface-SCOUT_REPORT_TYPE"></a>

**`SCOUT_REPORT_TYPE`** · `packages/agent-factory/src/pi/scout-tool.ts:24` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_REPORT_TYPE
```

The custom message that carries a scout's report to a coder.

<a id="interface-SCOUT_TOOL_DESCRIPTION"></a>

**`SCOUT_TOOL_DESCRIPTION`** · `packages/agent-factory/src/pi/scout-tool.ts:26-33` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_TOOL_DESCRIPTION
```

<a id="interface-SCOUT_TOOL_NAME"></a>

**`SCOUT_TOOL_NAME`** · `packages/agent-factory/src/pi/scout-tool.ts:22` · constant · ×0 files · ×0 uses

```ts
export const SCOUT_TOOL_NAME
```

<a id="interface-ScoutCaller"></a>

**`ScoutCaller`** · `packages/agent-factory/src/pi/scout-tool.ts:53` · type · ×0 files · ×0 uses

```ts
export type ScoutCaller
```

Who calls `scout`: the cwd the scout explores and the session its notices and joins are recorded for.

<a id="interface-ScoutReportDraft"></a>

**`ScoutReportDraft`** · `packages/agent-factory/src/pi/scout-tool.ts:79` · type · ×0 files · ×0 uses

```ts
export type ScoutReportDraft
```

<a id="interface-ScoutToolOptions"></a>

**`ScoutToolOptions`** · `packages/agent-factory/src/pi/scout-tool.ts:61-66` · interface · ×0 files · ×0 uses

```ts
export interface ScoutToolOptions
```

<a id="interface-scoutEnded"></a>

**`scoutEnded`** · `packages/agent-factory/src/pi/scout-tool.ts:81-83` · function · ×0 files · ×0 uses

```ts
export function scoutEnded(scout: ScoutView): boolean
```

<a id="interface-scoutReportText"></a>

**`scoutReportText`** · `packages/agent-factory/src/pi/scout-tool.ts:86-89` · function · ×0 files · ×0 uses

```ts
export function scoutReportText(scout: ScoutView): string
```

`factory: scout <id> reported` (or how it ended) and its card's text.
