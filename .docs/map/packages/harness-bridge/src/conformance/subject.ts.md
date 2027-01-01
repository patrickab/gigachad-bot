# `packages/harness-bridge/src/conformance/subject.ts`

Defines what an engine adapter must supply to be conformance-tested, plus helpers all the suites share.

The suites know no adapter; they drive it only through this description, the subject. Its scenarios are messages that make the adapter's harness, typically a fake one, play a given turn shape such as a slow reply or a failing tool call.

Consumes:
- The engine contract of harness-bridge, never anything of an adapter

Provides:
- The contract between the suites and an adapter's tests: connection, stopping what serves the engine, workspaces, scenarios and tool names
- Engine connections opened before a suite's tests and closed after them, one per call of the helper; some suites take two
- The harness's declared capabilities, on which suites gate
- Creation of a session of the subject's harness and model, by default with an empty agent in a fresh workspace
- Helpers to read events, merge them into the items a client then holds (`item.appended` included), await transcripts and catch expected rejections

Invariants:
- Suites gate on the capabilities of the subject's harness, never on the engine's whole set
- The engine and capability helpers must be called inside a `describe`, engine first; their getters work only once its setup ran

Facts:
- The event reader's `until` first searches the events already read and answers the earliest match, so waiting for a repeated event returns the old one
- The comment of an optional scenario says whether its tests fail, are skipped or check less without it; the type enforces nothing of that
- Operations expected to reject `not_found` are passed unstarted and run one at a time: a rejection started early would stand unhandled
- Without a way to end an idle harness process, the check that a new process starts with a replaced agent definition is skipped
- A turn's own items are read once after it ended; `transcriptWhen` is only for items added while a turn runs or after it, and fails after 15 seconds

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imported by

- [`packages/harness-bridge/src/conformance/btw.ts`](btw.ts.md)
- [`packages/harness-bridge/src/conformance/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/conformance/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/conformance/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/conformance/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/conformance/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/conformance/definitions.ts`](definitions.ts.md)
- [`packages/harness-bridge/src/conformance/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/conformance/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/conformance/harnesses.ts`](harnesses.ts.md)
- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/conformance/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/conformance/modelRequests.ts`](modelRequests.ts.md)
- [`packages/harness-bridge/src/conformance/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/conformance/notices.ts`](notices.ts.md)
- [`packages/harness-bridge/src/conformance/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/conformance/removeTurn.ts`](removeTurn.ts.md)
- [`packages/harness-bridge/src/conformance/resourceUsage.ts`](resourceUsage.ts.md)
- [`packages/harness-bridge/src/conformance/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/conformance/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/conformance/sessionListing.ts`](sessionListing.ts.md)
- [`packages/harness-bridge/src/conformance/setAgent.ts`](setAgent.ts.md)
- [`packages/harness-bridge/src/conformance/statusItems.ts`](statusItems.ts.md)
- [`packages/harness-bridge/src/conformance/stepHooks.ts`](stepHooks.ts.md)
- [`packages/harness-bridge/src/conformance/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/conformance/toolServer.ts`](toolServer.ts.md)
- [`packages/harness-bridge/src/conformance/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/conformance/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/conformance/turns.ts`](turns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceSubject`](#interface-ConformanceSubject) | type | ×29 | ×35 |  | `packages/harness-bridge/src/conformance/subject.ts:314-354` |
| [`useEngine`](#interface-useEngine) | function | ×28 | ×31 | Connects before the enclosing `describe`'s tests and closes after them; answers a getter for use inside tests. | `packages/harness-bridge/src/conformance/subject.ts:368-380` |
| [`useHarnessCapabilities`](#interface-useHarnessCapabilities) | function | ×23 | ×23 | The capabilities `harnesses()` lists for the subject's harness, which may be fewer than the engine's; suites gate on… | `packages/harness-bridge/src/conformance/subject.ts:393-407` |
| [`rejectionOf`](#interface-rejectionOf) | function | ×17 | ×38 | The rejection of `operation`; fails the test unless it rejects with an `EngineError`. | `packages/harness-bridge/src/conformance/subject.ts:109-118` |
| [`createSubjectSession`](#interface-createSubjectSession) | function | ×14 | ×15 | Creates a session of the subject's harness and model, by default with an empty agent in a fresh workspace. | `packages/harness-bridge/src/conformance/subject.ts:59-71` |
| [`newSubjectSession`](#interface-newSubjectSession) | function | ×13 | ×13 | Creates a session as `createSubjectSession` does and answers its id. | `packages/harness-bridge/src/conformance/subject.ts:74-80` |
| [`transcriptOf`](#interface-transcriptOf) | function | ×10 | ×21 |  | `packages/harness-bridge/src/conformance/subject.ts:127-129` |
| [`completeTurn`](#interface-completeTurn) | function | ×9 | ×9 | Sends `text` and expects its turn to complete. | `packages/harness-bridge/src/conformance/subject.ts:88-92` |
| [`readEvents`](#interface-readEvents) | function | ×9 | ×22 |  | `packages/harness-bridge/src/conformance/subject.ts:417-436` |
| [`textMessage`](#interface-textMessage) | function | ×9 | ×35 |  | `packages/harness-bridge/src/conformance/subject.ts:54-56` |
| [`isAssistantItemAdded`](#interface-isAssistantItemAdded) | function | ×4 | ×5 |  | `packages/harness-bridge/src/conformance/subject.ts:172-174` |
| [`requiredScenario`](#interface-requiredScenario) | function | ×4 | ×6 |  | `packages/harness-bridge/src/conformance/subject.ts:356-365` |
| [`ConformanceScenarios`](#interface-ConformanceScenarios) | type | ×3 | ×3 | Each scenario returns the text of a user message; sent to a session, it makes the subject's (typically fake) harness… | `packages/harness-bridge/src/conformance/subject.ts:180-271` |
| [`EMPTY_AGENT`](#interface-EMPTY_AGENT) | constant | ×3 | ×11 |  | `packages/harness-bridge/src/conformance/subject.ts:25` |
| [`LoadedDefinition`](#interface-LoadedDefinition) | type | ×3 | ×4 | What a fake harness process reports of its own start. | `packages/harness-bridge/src/conformance/subject.ts:303-312` |
| [`assistantTextsOf`](#interface-assistantTextsOf) | function | ×3 | ×7 |  | `packages/harness-bridge/src/conformance/subject.ts:131-134` |
| [`conversationOnlyUnlessFileRestore`](#interface-conversationOnlyUnlessFileRestore) | function | ×3 | ×3 | Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not. | `packages/harness-bridge/src/conformance/subject.ts:383-387` |
| [`expectAllNotFound`](#interface-expectAllNotFound) | function | ×3 | ×3 |  | `packages/harness-bridge/src/conformance/subject.ts:120-125` |
| [`isEndOf`](#interface-isEndOf) | function | ×3 | ×4 |  | `packages/harness-bridge/src/conformance/subject.ts:168-170` |
| [`pause`](#interface-pause) | function | ×3 | ×4 |  | `packages/harness-bridge/src/conformance/subject.ts:50-52` |
| [`turnResultOf`](#interface-turnResultOf) | function | ×3 | ×3 | Sends `text` and answers how its turn ended. | `packages/harness-bridge/src/conformance/subject.ts:83-85` |
| [`EventReader`](#interface-EventReader) | type | ×2 | ×2 | A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. | `packages/harness-bridge/src/conformance/subject.ts:410-415` |
| [`endedResultOf`](#interface-endedResultOf) | function | ×2 | ×2 | The result the `turn.ended` event of `turn` carries. | `packages/harness-bridge/src/conformance/subject.ts:162-164` |
| [`itemEventsUntilEnded`](#interface-itemEventsUntilEnded) | function | ×2 | ×2 | The items of `item.added` and `item.updated` events up to the end of `turn`. | `packages/harness-bridge/src/conformance/subject.ts:142-145` |
| [`summedUsage`](#interface-summedUsage) | function | ×2 | ×4 | `usages` added up, without the null ones; `costUsd` is null when none reported a cost. | `packages/harness-bridge/src/conformance/subject.ts:95-106` |
| [`turnsOfTranscript`](#interface-turnsOfTranscript) | function | ×2 | ×12 | The turn of each transcript item, in transcript order. | `packages/harness-bridge/src/conformance/subject.ts:137-139` |
| [`ReportedContextUsage`](#interface-ReportedContextUsage) | type | ×1 | ×3 | Token counts a harness reports for the parts of its context that a `ContextBreakdown` names. | `packages/harness-bridge/src/conformance/subject.ts:287-300` |
| [`eventsUntil`](#interface-eventsUntil) | function | ×1 | ×4 | The events up to and including the first one `isLast` accepts. | `packages/harness-bridge/src/conformance/subject.ts:439-446` |
| [`isLiveEvent`](#interface-isLiveEvent) | function | ×1 | ×1 | Whether `event` is a live event, which no replay holds. | `packages/harness-bridge/src/conformance/subject.ts:449-451` |
| [`mergedItemsOf`](#interface-mergedItemsOf) | function | ×1 | ×4 | The items as a client holds them after merging `events` in order, by first sight; unknown items' additions are ignored. | `packages/harness-bridge/src/conformance/subject.ts:148-159` |
| [`transcriptWhen`](#interface-transcriptWhen) | function | ×1 | ×1 | Polls until the transcript satisfies `isAdded`, for items added while a turn runs or after it. A turn's own items need… | `packages/harness-bridge/src/conformance/subject.ts:34-48` |
| [`CONNECT_TIMEOUT_MS`](#interface-CONNECT_TIMEOUT_MS) | constant | ×0 | ×0 | Suites start the engine themselves; allow a slow adapter to connect. | `packages/harness-bridge/src/conformance/subject.ts:23` |
| [`ReportedRow`](#interface-ReportedRow) | type | ×0 | ×0 |  | `packages/harness-bridge/src/conformance/subject.ts:284` |
| [`ScenarioFold`](#interface-ScenarioFold) | type | ×0 | ×0 |  | `packages/harness-bridge/src/conformance/subject.ts:273-282` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `packages/harness-bridge/src/conformance/subject.ts:314-354` · type · ×29 files · ×35 uses

```ts
export type ConformanceSubject
```

<a id="interface-useEngine"></a>

**`useEngine`** · `packages/harness-bridge/src/conformance/subject.ts:368-380` · function · ×28 files · ×31 uses

```ts
export function useEngine(subject: ConformanceSubject): () => Engine
```

Connects before the enclosing `describe`'s tests and closes after them; answers a getter for use inside tests.

<a id="interface-useHarnessCapabilities"></a>

**`useHarnessCapabilities`** · `packages/harness-bridge/src/conformance/subject.ts:393-407` · function · ×23 files · ×23 uses

```ts
export function useHarnessCapabilities(
  subject: ConformanceSubject,
  engine: () => Engine,
): () => ReadonlySet<Capability>
```

The capabilities `harnesses()` lists for the subject's harness, which may be fewer than the engine's; suites gate on
these. Call after `useEngine`; answers a getter for use inside tests.

<a id="interface-rejectionOf"></a>

**`rejectionOf`** · `packages/harness-bridge/src/conformance/subject.ts:109-118` · function · ×17 files · ×38 uses

```ts
export async function rejectionOf(operation: Promise<unknown>): Promise<EngineError>
```

The rejection of `operation`; fails the test unless it rejects with an `EngineError`.

<a id="interface-createSubjectSession"></a>

**`createSubjectSession`** · `packages/harness-bridge/src/conformance/subject.ts:59-71` · function · ×14 files · ×15 uses

```ts
export async function createSubjectSession(
  engine: Engine,
  subject: ConformanceSubject,
  options: Partial<Parameters<Engine["createSession"]>[0]> = {},
): Promise<SessionSummary>
```

Creates a session of the subject's harness and model, by default with an empty agent in a fresh workspace.

<a id="interface-newSubjectSession"></a>

**`newSubjectSession`** · `packages/harness-bridge/src/conformance/subject.ts:74-80` · function · ×13 files · ×13 uses

```ts
export async function newSubjectSession(
  engine: Engine,
  subject: ConformanceSubject,
  options?: Parameters<typeof createSubjectSession>[2],
): Promise<SessionId>
```

Creates a session as `createSubjectSession` does and answers its id.

<a id="interface-transcriptOf"></a>

**`transcriptOf`** · `packages/harness-bridge/src/conformance/subject.ts:127-129` · function · ×10 files · ×21 uses

```ts
export async function transcriptOf(engine: Engine, session: SessionId): Promise<TranscriptItem[]>
```

<a id="interface-completeTurn"></a>

**`completeTurn`** · `packages/harness-bridge/src/conformance/subject.ts:88-92` · function · ×9 files · ×9 uses

```ts
export async function completeTurn(engine: Engine, session: SessionId, text: string): Promise<TurnId>
```

Sends `text` and expects its turn to complete.

<a id="interface-readEvents"></a>

**`readEvents`** · `packages/harness-bridge/src/conformance/subject.ts:417-436` · function · ×9 files · ×22 uses

```ts
export function readEvents(stream: AsyncIterable<EngineEvent>): EventReader
```

<a id="interface-textMessage"></a>

**`textMessage`** · `packages/harness-bridge/src/conformance/subject.ts:54-56` · function · ×9 files · ×35 uses

```ts
export function textMessage(text: string): UserContent[]
```

<a id="interface-isAssistantItemAdded"></a>

**`isAssistantItemAdded`** · `packages/harness-bridge/src/conformance/subject.ts:172-174` · function · ×4 files · ×5 uses

```ts
export function isAssistantItemAdded(event: EngineEvent): boolean
```

<a id="interface-requiredScenario"></a>

**`requiredScenario`** · `packages/harness-bridge/src/conformance/subject.ts:356-365` · function · ×4 files · ×6 uses

```ts
export function requiredScenario<Name extends keyof ConformanceScenarios>(
  subject: ConformanceSubject,
  name: Name,
): NonNullable<ConformanceScenarios[Name]>
```

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `packages/harness-bridge/src/conformance/subject.ts:180-271` · type · ×3 files · ×3 uses

```ts
export type ConformanceScenarios
```

Each scenario returns the text of a user message; sent to a session, it makes the subject's (typically fake) harness
play the described turn. Without an optional scenario, its tests fail or are skipped, as noted on each.

<a id="interface-EMPTY_AGENT"></a>

**`EMPTY_AGENT`** · `packages/harness-bridge/src/conformance/subject.ts:25` · constant · ×3 files · ×11 uses

```ts
export const EMPTY_AGENT: AgentDefinition
```

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `packages/harness-bridge/src/conformance/subject.ts:303-312` · type · ×3 files · ×4 uses

```ts
export type LoadedDefinition
```

What a fake harness process reports of its own start.

<a id="interface-assistantTextsOf"></a>

**`assistantTextsOf`** · `packages/harness-bridge/src/conformance/subject.ts:131-134` · function · ×3 files · ×7 uses

```ts
export async function assistantTextsOf(engine: Engine, session: SessionId, turn: TurnId): Promise<string[]>
```

<a id="interface-conversationOnlyUnlessFileRestore"></a>

**`conversationOnlyUnlessFileRestore`** · `packages/harness-bridge/src/conformance/subject.ts:383-387` · function · ×3 files · ×3 uses

```ts
export function conversationOnlyUnlessFileRestore(
  capabilities: ReadonlySet<Capability>,
): { restoreFiles: false } | undefined
```

Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not.

<a id="interface-expectAllNotFound"></a>

**`expectAllNotFound`** · `packages/harness-bridge/src/conformance/subject.ts:120-125` · function · ×3 files · ×3 uses

```ts
export async function expectAllNotFound(operations: (() => Promise<unknown>)[]): Promise<void>
```

<a id="interface-isEndOf"></a>

**`isEndOf`** · `packages/harness-bridge/src/conformance/subject.ts:168-170` · function · ×3 files · ×4 uses

```ts
export function isEndOf(turn: TurnId): (event: EngineEvent) => event is TurnEnded
```

<a id="interface-pause"></a>

**`pause`** · `packages/harness-bridge/src/conformance/subject.ts:50-52` · function · ×3 files · ×4 uses

```ts
export function pause(milliseconds: number): Promise<void>
```

<a id="interface-turnResultOf"></a>

**`turnResultOf`** · `packages/harness-bridge/src/conformance/subject.ts:83-85` · function · ×3 files · ×3 uses

```ts
export async function turnResultOf(engine: Engine, session: SessionId, text: string): Promise<TurnResult>
```

Sends `text` and answers how its turn ended.

<a id="interface-EventReader"></a>

**`EventReader`** · `packages/harness-bridge/src/conformance/subject.ts:410-415` · type · ×2 files · ×2 uses

```ts
export type EventReader
```

A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled.

<a id="interface-endedResultOf"></a>

**`endedResultOf`** · `packages/harness-bridge/src/conformance/subject.ts:162-164` · function · ×2 files · ×2 uses

```ts
export async function endedResultOf(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TurnResult>
```

The result the `turn.ended` event of `turn` carries.

<a id="interface-itemEventsUntilEnded"></a>

**`itemEventsUntilEnded`** · `packages/harness-bridge/src/conformance/subject.ts:142-145` · function · ×2 files · ×2 uses

```ts
export async function itemEventsUntilEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TranscriptItem[]>
```

The items of `item.added` and `item.updated` events up to the end of `turn`.

<a id="interface-summedUsage"></a>

**`summedUsage`** · `packages/harness-bridge/src/conformance/subject.ts:95-106` · function · ×2 files · ×4 uses

```ts
export function summedUsage(usages: readonly (TurnUsage | null)[]): TurnUsage
```

`usages` added up, without the null ones; `costUsd` is null when none reported a cost.

<a id="interface-turnsOfTranscript"></a>

**`turnsOfTranscript`** · `packages/harness-bridge/src/conformance/subject.ts:137-139` · function · ×2 files · ×12 uses

```ts
export async function turnsOfTranscript(engine: Engine, session: SessionId): Promise<TurnId[]>
```

The turn of each transcript item, in transcript order.

<a id="interface-ReportedContextUsage"></a>

**`ReportedContextUsage`** · `packages/harness-bridge/src/conformance/subject.ts:287-300` · type · ×1 files · ×3 uses

```ts
export type ReportedContextUsage
```

Token counts a harness reports for the parts of its context that a `ContextBreakdown` names.

<a id="interface-eventsUntil"></a>

**`eventsUntil`** · `packages/harness-bridge/src/conformance/subject.ts:439-446` · function · ×1 files · ×4 uses

```ts
export async function eventsUntil(
  events: AsyncIterator<EngineEvent>,
  isLast: (event: EngineEvent) => boolean,
): Promise<EngineEvent[]>
```

The events up to and including the first one `isLast` accepts.

<a id="interface-isLiveEvent"></a>

**`isLiveEvent`** · `packages/harness-bridge/src/conformance/subject.ts:449-451` · function · ×1 files · ×1 uses

```ts
export function isLiveEvent(event: EngineEvent): boolean
```

Whether `event` is a live event, which no replay holds.

<a id="interface-mergedItemsOf"></a>

**`mergedItemsOf`** · `packages/harness-bridge/src/conformance/subject.ts:148-159` · function · ×1 files · ×4 uses

```ts
export function mergedItemsOf(events: readonly EngineEvent[]): TranscriptItem[]
```

The items as a client holds them after merging `events` in order, by first sight; unknown items' additions are ignored.

<a id="interface-transcriptWhen"></a>

**`transcriptWhen`** · `packages/harness-bridge/src/conformance/subject.ts:34-48` · function · ×1 files · ×1 uses

```ts
export async function transcriptWhen(
  engine: Engine,
  session: SessionId,
  isAdded: (items: TranscriptItem[]) => boolean,
): Promise<TranscriptItem[]>
```

Polls until the transcript satisfies `isAdded`, for items added while a turn runs or after it.
A turn's own items need no wait once it ended.

<a id="interface-CONNECT_TIMEOUT_MS"></a>

**`CONNECT_TIMEOUT_MS`** · `packages/harness-bridge/src/conformance/subject.ts:23` · constant · ×0 files · ×0 uses

```ts
export const CONNECT_TIMEOUT_MS
```

Suites start the engine themselves; allow a slow adapter to connect.

<a id="interface-ReportedRow"></a>

**`ReportedRow`** · `packages/harness-bridge/src/conformance/subject.ts:284` · type · ×0 files · ×0 uses

```ts
export type ReportedRow
```

<a id="interface-ScenarioFold"></a>

**`ScenarioFold`** · `packages/harness-bridge/src/conformance/subject.ts:273-282` · type · ×0 files · ×0 uses

```ts
export type ScenarioFold
```
