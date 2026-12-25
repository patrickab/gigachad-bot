# `packages/harness-bridge/src/conformance/subject.ts`

Defines what an engine adapter must supply to be conformance-tested, plus helpers all the suites share.

The suites know no adapter; they drive it only through this description, the subject. Its scenarios are messages that make the adapter's harness, typically a fake one, play a given turn shape such as a slow reply or a failing tool call.

Consumes:
- The engine contract of harness-bridge, never anything of an adapter

Provides:
- The contract between the suites and an adapter's tests: connection, workspaces, scenarios, tool names and expected meters
- Engine connections opened before a suite's tests and closed after them, one per call of the helper; some suites take two
- The harness's declared capabilities, on which suites gate
- Helpers to read events, await transcripts and catch expected rejections

Invariants:
- Suites gate on the capabilities of the subject's harness, never on the engine's whole set
- The engine and capability helpers must be called inside a `describe`, engine first; their getters work only once its setup ran

Facts:
- The event reader's `until` first searches the events already read and answers the earliest match, so waiting for a repeated event returns the old one
- Transcript items and tool outputs can land after a turn ended, so some checks on them poll with `transcriptWhen`, which fails after 15 seconds
- The comment of an optional scenario names the capability it belongs to; the type does not enforce that a harness declaring it has the scenario
- Optional scenarios behave differently per suite when missing: some suites throw where the capability is declared, others skip silently
- Without a way to end an idle harness process, the check that a new process starts with a replaced agent definition is skipped
- A helper two suites need belongs here, not copied into each

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imported by

- [`packages/harness-bridge/src/conformance/btw.ts`](btw.ts.md)
- [`packages/harness-bridge/src/conformance/capabilities.ts`](capabilities.ts.md)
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
- [`packages/harness-bridge/src/conformance/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceSubject`](#interface-ConformanceSubject) | type | ×31 | ×42 |  | `packages/harness-bridge/src/conformance/subject.ts:200-241` |
| [`useEngine`](#interface-useEngine) | function | ×30 | ×33 | Connects once before the enclosing `describe`'s tests and closes after them. Call inside a `describe`; read the engine… | `packages/harness-bridge/src/conformance/subject.ts:247-259` |
| [`useHarnessCapabilities`](#interface-useHarnessCapabilities) | function | ×25 | ×25 | Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.… | `packages/harness-bridge/src/conformance/subject.ts:272-286` |
| [`rejectionOf`](#interface-rejectionOf) | function | ×14 | ×30 | The rejection of `operation` as an `EngineError`; fails the test when it resolves or rejects otherwise. | `packages/harness-bridge/src/conformance/subject.ts:55-64` |
| [`textMessage`](#interface-textMessage) | function | ×7 | ×25 | A user message of one text part. | `packages/harness-bridge/src/conformance/subject.ts:50-52` |
| [`readEvents`](#interface-readEvents) | function | ×6 | ×18 |  | `packages/harness-bridge/src/conformance/subject.ts:296-315` |
| [`ConformanceScenarios`](#interface-ConformanceScenarios) | type | ×5 | ×6 | The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that… | `packages/harness-bridge/src/conformance/subject.ts:91-155` |
| [`transcriptOf`](#interface-transcriptOf) | function | ×5 | ×10 |  | `packages/harness-bridge/src/conformance/subject.ts:66-68` |
| [`isAssistantItemAdded`](#interface-isAssistantItemAdded) | function | ×4 | ×5 |  | `packages/harness-bridge/src/conformance/subject.ts:86-88` |
| [`LoadedDefinition`](#interface-LoadedDefinition) | type | ×3 | ×4 | What a fake harness process reports of its own start. | `packages/harness-bridge/src/conformance/subject.ts:189-198` |
| [`conversationOnlyUnlessFileRestore`](#interface-conversationOnlyUnlessFileRestore) | function | ×3 | ×3 | Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not. | `packages/harness-bridge/src/conformance/subject.ts:262-266` |
| [`pause`](#interface-pause) | function | ×3 | ×7 |  | `packages/harness-bridge/src/conformance/subject.ts:45-47` |
| [`transcriptWhen`](#interface-transcriptWhen) | function | ×3 | ×8 | The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends. | `packages/harness-bridge/src/conformance/subject.ts:29-43` |
| [`itemEventsUntilEnded`](#interface-itemEventsUntilEnded) | function | ×2 | ×2 | Items of `item.added` / `item.updated` events up to the end of `turn`. | `packages/harness-bridge/src/conformance/subject.ts:76-84` |
| [`turnsOfTranscript`](#interface-turnsOfTranscript) | function | ×2 | ×12 | The turns the session's transcript holds items of, in transcript order and repeated per item. | `packages/harness-bridge/src/conformance/subject.ts:71-73` |
| [`CONNECT_TIMEOUT_MS`](#interface-CONNECT_TIMEOUT_MS) | constant | ×1 | ×1 | Suites start the engine themselves; allow a slow adapter to connect. | `packages/harness-bridge/src/conformance/subject.ts:23` |
| [`EventReader`](#interface-EventReader) | type | ×1 | ×1 | A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. | `packages/harness-bridge/src/conformance/subject.ts:289-294` |
| [`ReportedContextUsage`](#interface-ReportedContextUsage) | type | ×1 | ×1 | Token counts a harness reports for the parts of its context that a `ContextBreakdown` names. | `packages/harness-bridge/src/conformance/subject.ts:173-186` |
| [`isLiveEvent`](#interface-isLiveEvent) | function | ×1 | ×1 | Whether `event` is one of the contract's live events, which no replay holds. | `packages/harness-bridge/src/conformance/subject.ts:318-320` |
| [`ReportedRow`](#interface-ReportedRow) | type | ×0 | ×0 | A named token count a harness reports inside a part. | `packages/harness-bridge/src/conformance/subject.ts:170` |
| [`ScenarioFold`](#interface-ScenarioFold) | type | ×0 | ×0 | A fold the `foldContext` scenario makes. | `packages/harness-bridge/src/conformance/subject.ts:158-167` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `packages/harness-bridge/src/conformance/subject.ts:200-241` · type · ×31 files · ×42 uses

```ts
export type ConformanceSubject
```

<a id="interface-useEngine"></a>

**`useEngine`** · `packages/harness-bridge/src/conformance/subject.ts:247-259` · function · ×30 files · ×33 uses

```ts
export function useEngine(subject: ConformanceSubject): () => Engine
```

Connects once before the enclosing `describe`'s tests and closes after them.
Call inside a `describe`; read the engine from the returned getter inside tests.

<a id="interface-useHarnessCapabilities"></a>

**`useHarnessCapabilities`** · `packages/harness-bridge/src/conformance/subject.ts:272-286` · function · ×25 files · ×25 uses

```ts
export function useHarnessCapabilities(
  subject: ConformanceSubject,
  engine: () => Engine,
): () => ReadonlySet<Capability>
```

Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.
Call inside a `describe`, after `useEngine`; read the set from the returned getter inside tests.

<a id="interface-rejectionOf"></a>

**`rejectionOf`** · `packages/harness-bridge/src/conformance/subject.ts:55-64` · function · ×14 files · ×30 uses

```ts
export async function rejectionOf(operation: Promise<unknown>): Promise<EngineError>
```

The rejection of `operation` as an `EngineError`; fails the test when it resolves or rejects otherwise.

<a id="interface-textMessage"></a>

**`textMessage`** · `packages/harness-bridge/src/conformance/subject.ts:50-52` · function · ×7 files · ×25 uses

```ts
export function textMessage(text: string): UserContent[]
```

A user message of one text part.

<a id="interface-readEvents"></a>

**`readEvents`** · `packages/harness-bridge/src/conformance/subject.ts:296-315` · function · ×6 files · ×18 uses

```ts
export function readEvents(stream: AsyncIterable<EngineEvent>): EventReader
```

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `packages/harness-bridge/src/conformance/subject.ts:91-155` · type · ×5 files · ×6 uses

```ts
export type ConformanceScenarios
```

The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that turn.

<a id="interface-transcriptOf"></a>

**`transcriptOf`** · `packages/harness-bridge/src/conformance/subject.ts:66-68` · function · ×5 files · ×10 uses

```ts
export async function transcriptOf(engine: Engine, session: SessionId): Promise<TranscriptItem[]>
```

<a id="interface-isAssistantItemAdded"></a>

**`isAssistantItemAdded`** · `packages/harness-bridge/src/conformance/subject.ts:86-88` · function · ×4 files · ×5 uses

```ts
export function isAssistantItemAdded(event: EngineEvent): boolean
```

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `packages/harness-bridge/src/conformance/subject.ts:189-198` · type · ×3 files · ×4 uses

```ts
export type LoadedDefinition
```

What a fake harness process reports of its own start.

<a id="interface-conversationOnlyUnlessFileRestore"></a>

**`conversationOnlyUnlessFileRestore`** · `packages/harness-bridge/src/conformance/subject.ts:262-266` · function · ×3 files · ×3 uses

```ts
export function conversationOnlyUnlessFileRestore(
  capabilities: ReadonlySet<Capability>,
): { restoreFiles: false } | undefined
```

Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not.

<a id="interface-pause"></a>

**`pause`** · `packages/harness-bridge/src/conformance/subject.ts:45-47` · function · ×3 files · ×7 uses

```ts
export function pause(milliseconds: number): Promise<void>
```

<a id="interface-transcriptWhen"></a>

**`transcriptWhen`** · `packages/harness-bridge/src/conformance/subject.ts:29-43` · function · ×3 files · ×8 uses

```ts
export async function transcriptWhen(
  engine: Engine,
  session: SessionId,
  isComplete: (items: TranscriptItem[]) => boolean,
): Promise<TranscriptItem[]>
```

The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends.

<a id="interface-itemEventsUntilEnded"></a>

**`itemEventsUntilEnded`** · `packages/harness-bridge/src/conformance/subject.ts:76-84` · function · ×2 files · ×2 uses

```ts
export async function itemEventsUntilEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TranscriptItem[]>
```

Items of `item.added` / `item.updated` events up to the end of `turn`.

<a id="interface-turnsOfTranscript"></a>

**`turnsOfTranscript`** · `packages/harness-bridge/src/conformance/subject.ts:71-73` · function · ×2 files · ×12 uses

```ts
export async function turnsOfTranscript(engine: Engine, session: SessionId): Promise<TurnId[]>
```

The turns the session's transcript holds items of, in transcript order and repeated per item.

<a id="interface-CONNECT_TIMEOUT_MS"></a>

**`CONNECT_TIMEOUT_MS`** · `packages/harness-bridge/src/conformance/subject.ts:23` · constant · ×1 files · ×1 uses

```ts
export const CONNECT_TIMEOUT_MS
```

Suites start the engine themselves; allow a slow adapter to connect.

<a id="interface-EventReader"></a>

**`EventReader`** · `packages/harness-bridge/src/conformance/subject.ts:289-294` · type · ×1 files · ×1 uses

```ts
export type EventReader
```

A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled.

<a id="interface-ReportedContextUsage"></a>

**`ReportedContextUsage`** · `packages/harness-bridge/src/conformance/subject.ts:173-186` · type · ×1 files · ×1 uses

```ts
export type ReportedContextUsage
```

Token counts a harness reports for the parts of its context that a `ContextBreakdown` names.

<a id="interface-isLiveEvent"></a>

**`isLiveEvent`** · `packages/harness-bridge/src/conformance/subject.ts:318-320` · function · ×1 files · ×1 uses

```ts
export function isLiveEvent(event: EngineEvent): boolean
```

Whether `event` is one of the contract's live events, which no replay holds.

<a id="interface-ReportedRow"></a>

**`ReportedRow`** · `packages/harness-bridge/src/conformance/subject.ts:170` · type · ×0 files · ×0 uses

```ts
export type ReportedRow
```

A named token count a harness reports inside a part.

<a id="interface-ScenarioFold"></a>

**`ScenarioFold`** · `packages/harness-bridge/src/conformance/subject.ts:158-167` · type · ×0 files · ×0 uses

```ts
export type ScenarioFold
```

A fold the `foldContext` scenario makes.
