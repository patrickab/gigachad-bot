# `packages/harness-bridge/src/conformance/subject.ts`

What a conformance suite is run against, plus the engine connection and event reader every suite file shares.

Defines ConformanceSubject and ConformanceScenarios (the prompt texts that make a harness run each turn shape). Suites use only the Engine contract.

Consumes:
- Engine contract types

Provides:
- ConformanceSubject, ConformanceScenarios, LoadedDefinition
- useEngine, useHarnessCapabilities, transcriptWhen, readEvents, conversationOnlyUnlessFileRestore

Invariants:
- Suites gate on the capabilities of the subject's harness as harnesses() lists it, never the engine's whole set

Facts:
- rejectionOf is redefined in 12 suite files (capabilities, checkpoints, commands, dialogs, events, injectedContext, removeTurn, runHooks, sessionImport, sessionResync, setAgent, turnControl) in at least 3 shapes; textMessage in 4; none live here

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imported by

- [`packages/harness-bridge/src/conformance/browser.ts`](browser.ts.md)
- [`packages/harness-bridge/src/conformance/capabilities.ts`](capabilities.ts.md)
- [`packages/harness-bridge/src/conformance/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/conformance/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/conformance/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/conformance/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/conformance/contextInjection.ts`](contextInjection.ts.md)
- [`packages/harness-bridge/src/conformance/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/conformance/definitions.ts`](definitions.ts.md)
- [`packages/harness-bridge/src/conformance/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/conformance/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/conformance/harnesses.ts`](harnesses.ts.md)
- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)
- [`packages/harness-bridge/src/conformance/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/conformance/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/conformance/notices.ts`](notices.ts.md)
- [`packages/harness-bridge/src/conformance/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/conformance/removeTurn.ts`](removeTurn.ts.md)
- [`packages/harness-bridge/src/conformance/runHooks.ts`](runHooks.ts.md)
- [`packages/harness-bridge/src/conformance/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`packages/harness-bridge/src/conformance/sessionImport.ts`](sessionImport.ts.md)
- [`packages/harness-bridge/src/conformance/sessionListing.ts`](sessionListing.ts.md)
- [`packages/harness-bridge/src/conformance/sessionResync.ts`](sessionResync.ts.md)
- [`packages/harness-bridge/src/conformance/setAgent.ts`](setAgent.ts.md)
- [`packages/harness-bridge/src/conformance/statusItems.ts`](statusItems.ts.md)
- [`packages/harness-bridge/src/conformance/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/conformance/subagents.ts`](subagents.ts.md)
- [`packages/harness-bridge/src/conformance/toolServer.ts`](toolServer.ts.md)
- [`packages/harness-bridge/src/conformance/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/conformance/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/conformance/turns.ts`](turns.ts.md)
- [`packages/harness-bridge/src/conformance/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceSubject`](#interface-ConformanceSubject) | type | ×32 | ×50 |  | `packages/harness-bridge/src/conformance/subject.ts:152-206` |
| [`useEngine`](#interface-useEngine) | function | ×31 | ×34 | Connects once before the enclosing `describe`'s tests and closes after them. Call inside a `describe`; read the engine… | `packages/harness-bridge/src/conformance/subject.ts:212-224` |
| [`useHarnessCapabilities`](#interface-useHarnessCapabilities) | function | ×26 | ×26 | Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.… | `packages/harness-bridge/src/conformance/subject.ts:237-251` |
| [`ConformanceScenarios`](#interface-ConformanceScenarios) | type | ×6 | ×7 | The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that… | `packages/harness-bridge/src/conformance/subject.ts:42-111` |
| [`LoadedDefinition`](#interface-LoadedDefinition) | type | ×4 | ×6 | What a fake harness process reports of its own start. | `packages/harness-bridge/src/conformance/subject.ts:145-150` |
| [`readEvents`](#interface-readEvents) | function | ×4 | ×13 |  | `packages/harness-bridge/src/conformance/subject.ts:261-280` |
| [`conversationOnlyUnlessFileRestore`](#interface-conversationOnlyUnlessFileRestore) | function | ×3 | ×3 | Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not. | `packages/harness-bridge/src/conformance/subject.ts:227-231` |
| [`transcriptWhen`](#interface-transcriptWhen) | function | ×3 | ×8 | The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends. | `packages/harness-bridge/src/conformance/subject.ts:25-39` |
| [`CONNECT_TIMEOUT_MS`](#interface-CONNECT_TIMEOUT_MS) | constant | ×1 | ×1 | Suites start the engine themselves; allow a slow adapter to connect. | `packages/harness-bridge/src/conformance/subject.ts:19` |
| [`ReportedContextUsage`](#interface-ReportedContextUsage) | type | ×1 | ×1 | Token counts a harness reports for the parts of its context that a `ContextBreakdown` names. | `packages/harness-bridge/src/conformance/subject.ts:129-142` |
| [`EventReader`](#interface-EventReader) | type | ×0 | ×0 | A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled. | `packages/harness-bridge/src/conformance/subject.ts:254-259` |
| [`ReportedRow`](#interface-ReportedRow) | type | ×0 | ×0 | A named token count a harness reports inside a part. | `packages/harness-bridge/src/conformance/subject.ts:126` |
| [`ScenarioFold`](#interface-ScenarioFold) | type | ×0 | ×0 | A fold the `foldContext` scenario makes. | `packages/harness-bridge/src/conformance/subject.ts:114-123` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `packages/harness-bridge/src/conformance/subject.ts:152-206` · type · ×32 files · ×50 uses

```ts
export type ConformanceSubject
```

<a id="interface-useEngine"></a>

**`useEngine`** · `packages/harness-bridge/src/conformance/subject.ts:212-224` · function · ×31 files · ×34 uses

```ts
export function useEngine(subject: ConformanceSubject): () => Engine
```

Connects once before the enclosing `describe`'s tests and closes after them.
Call inside a `describe`; read the engine from the returned getter inside tests.

<a id="interface-useHarnessCapabilities"></a>

**`useHarnessCapabilities`** · `packages/harness-bridge/src/conformance/subject.ts:237-251` · function · ×26 files · ×26 uses

```ts
export function useHarnessCapabilities(
  subject: ConformanceSubject,
  engine: () => Engine,
): () => ReadonlySet<Capability>
```

Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.
Call inside a `describe`, after `useEngine`; read the set from the returned getter inside tests.

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `packages/harness-bridge/src/conformance/subject.ts:42-111` · type · ×6 files · ×7 uses

```ts
export type ConformanceScenarios
```

The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that turn.

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `packages/harness-bridge/src/conformance/subject.ts:145-150` · type · ×4 files · ×6 uses

```ts
export type LoadedDefinition
```

What a fake harness process reports of its own start.

<a id="interface-readEvents"></a>

**`readEvents`** · `packages/harness-bridge/src/conformance/subject.ts:261-280` · function · ×4 files · ×13 uses

```ts
export function readEvents(stream: AsyncIterable<EngineEvent>): EventReader
```

<a id="interface-conversationOnlyUnlessFileRestore"></a>

**`conversationOnlyUnlessFileRestore`** · `packages/harness-bridge/src/conformance/subject.ts:227-231` · function · ×3 files · ×3 uses

```ts
export function conversationOnlyUnlessFileRestore(
  capabilities: ReadonlySet<Capability>,
): { restoreFiles: false } | undefined
```

Options of `rewind` / `removeTurn`: the default where the harness restores files, conversation-only where not.

<a id="interface-transcriptWhen"></a>

**`transcriptWhen`** · `packages/harness-bridge/src/conformance/subject.ts:25-39` · function · ×3 files · ×8 uses

```ts
export async function transcriptWhen(
  engine: Engine,
  session: SessionId,
  isComplete: (items: TranscriptItem[]) => boolean,
): Promise<TranscriptItem[]>
```

The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends.

<a id="interface-CONNECT_TIMEOUT_MS"></a>

**`CONNECT_TIMEOUT_MS`** · `packages/harness-bridge/src/conformance/subject.ts:19` · constant · ×1 files · ×1 uses

```ts
export const CONNECT_TIMEOUT_MS
```

Suites start the engine themselves; allow a slow adapter to connect.

<a id="interface-ReportedContextUsage"></a>

**`ReportedContextUsage`** · `packages/harness-bridge/src/conformance/subject.ts:129-142` · type · ×1 files · ×1 uses

```ts
export type ReportedContextUsage
```

Token counts a harness reports for the parts of its context that a `ContextBreakdown` names.

<a id="interface-EventReader"></a>

**`EventReader`** · `packages/harness-bridge/src/conformance/subject.ts:254-259` · type · ×0 files · ×0 uses

```ts
export type EventReader
```

A session's events read on demand: `until` pulls only as far as it needs, `seen` holds everything pulled.

<a id="interface-ReportedRow"></a>

**`ReportedRow`** · `packages/harness-bridge/src/conformance/subject.ts:126` · type · ×0 files · ×0 uses

```ts
export type ReportedRow
```

A named token count a harness reports inside a part.

<a id="interface-ScenarioFold"></a>

**`ScenarioFold`** · `packages/harness-bridge/src/conformance/subject.ts:114-123` · type · ×0 files · ×0 uses

```ts
export type ScenarioFold
```

A fold the `foldContext` scenario makes.
