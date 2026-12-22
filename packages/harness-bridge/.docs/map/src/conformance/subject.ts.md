# `src/conformance/subject.ts`

Describes what a conformance suite runs against and shares the per-suite engine connection and event reader.

The subject gives harness, model, a workspace factory, scenario texts, tool names and, per capability, the extra facts or hooks its suite needs.

Consumes:
- Engine contract types

Provides:
- ConformanceSubject, ConformanceScenarios, LoadedDefinition, ReportedContextUsage, ReportedRow, ScenarioFold, useEngine, useHarnessCapabilities
- conversationOnlyUnlessFileRestore(capabilities): the options of rewind / removeTurn, undefined where the harness declares fileRestore, else { restoreFiles: false }; shared by the checkpoints, contextUsage and removeTurn suites
- readEvents(stream) / EventReader: reads a session's events on demand, `until` pulls only as far as the wanted event (a type guard narrows the result), `seen` holds everything pulled, `close` ends the stream; `until` throws if the stream ends first
- transcriptWhen(engine, session, isComplete): polls the transcript every 100 ms until `isComplete` holds, throws after 15 s
- Required scenarios: slowReply, reasoning, toolCall, writeFile, fail, busy, reportUsage, reply, loadedDefinition; required reportsTurnUsage
- Optional scenarios: readFile, holdSteer, revealPrompt, revealSteer, revealConversation, revealInjectedContext, listServerTools, callServerTool, askDialog, spawnSubagent, setStatus, notify, reportContextUsage, foldContext, pruneContext
- Optional: extras, nativeSession (write, continuedFile, optional appendExchange), readsPiExtras, commands, usageMeters, openBrowser, toolHookLimits, closeIdleProcess(session)

Invariants:
- Suites gate on the capabilities harnesses() lists for the subject's harness
- nativeSession.write puts the file outside the engine's own store
- readsPiExtras and toolHookLimits are declared by the subject, never inferred
- foldContext turns are 1-based positions in the session's turn order, the running turn included
- A fold whose range contains earlier folds of the session covers them as its children (an epoch)
- pruneContext's tool outputs are long enough that pruning them frees tokens for a short summary
- Every detail member of ScenarioFold and ReportedContextUsage is optional, so subjects that omit them compile unchanged
- holdSteer answers one assistant message before it waits for a steer, so a steer sent after that message reaches the running harness turn instead of being parked as a queued run
- appendExchange, revealConversation, revealInjectedContext and closeIdleProcess are optional, so subjects without them compile unchanged

## Directory

- [`src/conformance/`](../conformance.md)

## Imported by

- [`src/conformance/browser.ts`](browser.ts.md)
- [`src/conformance/capabilities.ts`](capabilities.ts.md)
- [`src/conformance/checkpoints.ts`](checkpoints.ts.md)
- [`src/conformance/commands.ts`](commands.ts.md)
- [`src/conformance/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`src/conformance/contextEdits.ts`](contextEdits.ts.md)
- [`src/conformance/contextInjection.ts`](contextInjection.ts.md)
- [`src/conformance/contextUsage.ts`](contextUsage.ts.md)
- [`src/conformance/definitions.ts`](definitions.ts.md)
- [`src/conformance/dialogs.ts`](dialogs.ts.md)
- [`src/conformance/events.ts`](events.ts.md)
- [`src/conformance/harnesses.ts`](harnesses.ts.md)
- [`src/conformance/index.ts`](index.ts.md)
- [`src/conformance/injectedContext.ts`](injectedContext.ts.md)
- [`src/conformance/modelSwitch.ts`](modelSwitch.ts.md)
- [`src/conformance/notices.ts`](notices.ts.md)
- [`src/conformance/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/conformance/removeTurn.ts`](removeTurn.ts.md)
- [`src/conformance/runHooks.ts`](runHooks.ts.md)
- [`src/conformance/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/conformance/sessionImport.ts`](sessionImport.ts.md)
- [`src/conformance/sessionListing.ts`](sessionListing.ts.md)
- [`src/conformance/sessionResync.ts`](sessionResync.ts.md)
- [`src/conformance/setAgent.ts`](setAgent.ts.md)
- [`src/conformance/statusItems.ts`](statusItems.ts.md)
- [`src/conformance/structuredOutput.ts`](structuredOutput.ts.md)
- [`src/conformance/subagents.ts`](subagents.ts.md)
- [`src/conformance/toolServer.ts`](toolServer.ts.md)
- [`src/conformance/transcript.ts`](transcript.ts.md)
- [`src/conformance/turnControl.ts`](turnControl.ts.md)
- [`src/conformance/turns.ts`](turns.ts.md)
- [`src/conformance/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceSubject`](#interface-ConformanceSubject) | type | ×32 | ×50 |  | `src/conformance/subject.ts:152-206` |
| [`useEngine`](#interface-useEngine) | function | ×31 | ×34 | Connects once before the enclosing `describe`'s tests and closes after them. Call inside a `describe`; read the engine… | `src/conformance/subject.ts:212-224` |
| [`useHarnessCapabilities`](#interface-useHarnessCapabilities) | function | ×26 | ×26 | Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.… | `src/conformance/subject.ts:237-251` |
| [`ConformanceScenarios`](#interface-ConformanceScenarios) | type | ×6 | ×7 | The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that… | `src/conformance/subject.ts:42-111` |
| [`LoadedDefinition`](#interface-LoadedDefinition) | type | ×4 | ×6 | What a fake harness process reports of its own start. | `src/conformance/subject.ts:145-150` |
| [`readEvents`](#interface-readEvents) | function | ×4 | ×13 |  | `src/conformance/subject.ts:261-280` |
| [`conversationOnlyUnlessFileRestore`](#interface-conversationOnlyUnlessFileRestore) | function | ×3 | ×3 | Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not. | `src/conformance/subject.ts:227-231` |
| [`transcriptWhen`](#interface-transcriptWhen) | function | ×3 | ×8 | The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends. | `src/conformance/subject.ts:25-39` |
| [`CONNECT_TIMEOUT_MS`](#interface-CONNECT_TIMEOUT_MS) | constant | ×1 | ×1 | Suites start the engine themselves; allow a slow adapter to connect. | `src/conformance/subject.ts:19` |
| [`ReportedContextUsage`](#interface-ReportedContextUsage) | type | ×1 | ×1 | Token counts a harness reports for the parts of its context that a `ContextBreakdown` names. | `src/conformance/subject.ts:129-142` |
| [`EventReader`](#interface-EventReader) | type | ×0 | ×0 | A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. | `src/conformance/subject.ts:254-259` |
| [`ReportedRow`](#interface-ReportedRow) | type | ×0 | ×0 | A named token count a harness reports inside a part. | `src/conformance/subject.ts:126` |
| [`ScenarioFold`](#interface-ScenarioFold) | type | ×0 | ×0 | A fold the `foldContext` scenario makes. | `src/conformance/subject.ts:114-123` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `src/conformance/subject.ts:152-206` · type · ×32 files · ×50 uses

```ts
export type ConformanceSubject
```

<a id="interface-useEngine"></a>

**`useEngine`** · `src/conformance/subject.ts:212-224` · function · ×31 files · ×34 uses

```ts
export function useEngine(subject: ConformanceSubject): () => Engine
```

Connects once before the enclosing `describe`'s tests and closes after them.
Call inside a `describe`; read the engine from the returned getter inside tests.

<a id="interface-useHarnessCapabilities"></a>

**`useHarnessCapabilities`** · `src/conformance/subject.ts:237-251` · function · ×26 files · ×26 uses

```ts
export function useHarnessCapabilities(
  subject: ConformanceSubject,
  engine: () => Engine,
): () => ReadonlySet<Capability>
```

Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.
Call inside a `describe`, after `useEngine`; read the set from the returned getter inside tests.

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `src/conformance/subject.ts:42-111` · type · ×6 files · ×7 uses

```ts
export type ConformanceScenarios
```

The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that turn.

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `src/conformance/subject.ts:145-150` · type · ×4 files · ×6 uses

```ts
export type LoadedDefinition
```

What a fake harness process reports of its own start.

<a id="interface-readEvents"></a>

**`readEvents`** · `src/conformance/subject.ts:261-280` · function · ×4 files · ×13 uses

```ts
export function readEvents(stream: AsyncIterable<EngineEvent>): EventReader
```

<a id="interface-conversationOnlyUnlessFileRestore"></a>

**`conversationOnlyUnlessFileRestore`** · `src/conformance/subject.ts:227-231` · function · ×3 files · ×3 uses

```ts
export function conversationOnlyUnlessFileRestore(
  capabilities: ReadonlySet<Capability>,
): { restoreFiles: false } | undefined
```

Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not.

<a id="interface-transcriptWhen"></a>

**`transcriptWhen`** · `src/conformance/subject.ts:25-39` · function · ×3 files · ×8 uses

```ts
export async function transcriptWhen(
  engine: Engine,
  session: SessionId,
  isComplete: (items: TranscriptItem[]) => boolean,
): Promise<TranscriptItem[]>
```

The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends.

<a id="interface-CONNECT_TIMEOUT_MS"></a>

**`CONNECT_TIMEOUT_MS`** · `src/conformance/subject.ts:19` · constant · ×1 files · ×1 uses

```ts
export const CONNECT_TIMEOUT_MS
```

Suites start the engine themselves; allow a slow adapter to connect.

<a id="interface-ReportedContextUsage"></a>

**`ReportedContextUsage`** · `src/conformance/subject.ts:129-142` · type · ×1 files · ×1 uses

```ts
export type ReportedContextUsage
```

Token counts a harness reports for the parts of its context that a `ContextBreakdown` names.

<a id="interface-EventReader"></a>

**`EventReader`** · `src/conformance/subject.ts:254-259` · type · ×0 files · ×0 uses

```ts
export type EventReader
```

A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled.

<a id="interface-ReportedRow"></a>

**`ReportedRow`** · `src/conformance/subject.ts:126` · type · ×0 files · ×0 uses

```ts
export type ReportedRow
```

A named token count a harness reports inside a part.

<a id="interface-ScenarioFold"></a>

**`ScenarioFold`** · `src/conformance/subject.ts:114-123` · type · ×0 files · ×0 uses

```ts
export type ScenarioFold
```

A fold the `foldContext` scenario makes.
