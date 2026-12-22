# `src/conformance/subject.ts`

Describes what a conformance suite runs against and shares the per-suite engine connection and event reader.

The subject gives harness, model, a workspace factory, scenario texts, tool names and, per capability, the extra facts or hooks its suite needs.

Consumes:
- Engine contract types

Provides:
- ConformanceSubject, ConformanceScenarios, LoadedDefinition, ReportedContextUsage, ReportedRow, ScenarioFold, useEngine, useHarnessCapabilities
- readEvents(stream) / EventReader: reads a session's events on demand, `until` pulls only as far as the wanted event (a type guard narrows the result), `seen` holds everything pulled, `close` ends the stream; shared by the dialogs, statusItems, pendingMessages and injectedContext suites; `until` throws if the stream ends first
- transcriptWhen(engine, session, isComplete): polls the transcript every 100 ms until `isComplete` holds, throws after 15 s; for suites reading items or outputs that land after the turn ends
- Required scenarios: slowReply, reasoning, toolCall, writeFile, fail, busy, reportUsage, reply, loadedDefinition
- reportUsage: reports token usage at least once while running (several times where the harness streams it), then runs until interrupted; used by the run hooks suite's onUsage tests
- Optional scenarios: readFile (one built-in read tool call; needed with toolHooks), holdSteer (steer tests of the pending messages suite), revealPrompt, revealSteer (needed with contextInjection), listServerTools, callServerTool (tool server suite), askDialog (dialogs), spawnSubagent (subagents)
- Optional scenario revealConversation (needed with resyncSessions): one assistant message holding the JSON array of the user/assistant message texts the harness holds as conversation before this turn, oldest first
- Optional scenario revealInjectedContext (needed with idleContext): one assistant message holding the JSON array of the injected context texts the harness holds at this turn, oldest first, as received (engine wrapping included, so suites check containment)
- Optional thread-feature scenarios: setStatus, notify (statusItems), reportContextUsage (contextUsage where the harness reports numbers), foldContext (contextFold), pruneContext (contextPrune)
- ScenarioFold: summary and 1-based turn range, plus optional title, ledger texts and freedTokens the harness records for the fold
- ReportedContextUsage: harness-reported token counts per ContextBreakdown part (systemPrompt incl. skills, contextFiles by path, builtinTools, mcpServers by name), plus optional detail: per-server tool rows, builtinToolRows, skill rows, conversation category counts (user, assistant, thinking, toolCalls, toolResults, other) and compactionReserveTokens
- Optional toolHookLimits: isFileCallSeenAsItem (a write's name and input are its tool_call item's: path, no content), isReadToolUngateable (alsoTools naming the read tool fails unsupported / toolHooks); the run hooks suite checks the limited behaviour instead
- Optional: extras, nativeSession, readsPiExtras, commands, usageMeters, openBrowser; required reportsTurnUsage
- Optional closeIdleProcess(session): ends the idle session's harness process as the engine's idle close does; the setAgent suite's new-process check is skipped without it
- nativeSession: write (a native session file with one finished exchange), continuedFile (the file the engine continues an imported session on), optional appendExchange(path, { user, assistant }) appending one finished exchange as the harness does outside the engine (needed with resyncSessions)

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
- [`src/conformance/modelSwitch.ts`](modelSwitch.ts.md)
- [`src/conformance/notices.ts`](notices.ts.md)
- [`src/conformance/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/conformance/removeTurn.ts`](removeTurn.ts.md)
- [`src/conformance/runHooks.ts`](runHooks.ts.md)
- [`src/conformance/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/conformance/sessionImport.ts`](sessionImport.ts.md)
- [`src/conformance/sessionListing.ts`](sessionListing.ts.md)
- [`src/conformance/sessionResync.ts`](sessionResync.ts.md)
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
| [`ConformanceSubject`](#interface-ConformanceSubject) | type | ×30 | ×47 |  | `src/conformance/subject.ts:145-193` |
| [`useEngine`](#interface-useEngine) | function | ×29 | ×32 | Connects once before the enclosing `describe`'s tests and closes after them. Call inside a `describe`; read the engine… | `src/conformance/subject.ts:199-211` |
| [`useHarnessCapabilities`](#interface-useHarnessCapabilities) | function | ×23 | ×23 | Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.… | `src/conformance/subject.ts:217-231` |
| [`ConformanceScenarios`](#interface-ConformanceScenarios) | type | ×6 | ×7 | The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that… | `src/conformance/subject.ts:41-104` |
| [`LoadedDefinition`](#interface-LoadedDefinition) | type | ×3 | ×5 | What a fake harness process reports of its own start. | `src/conformance/subject.ts:138-143` |
| [`transcriptWhen`](#interface-transcriptWhen) | function | ×2 | ×3 | The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends. | `src/conformance/subject.ts:24-38` |
| [`CONNECT_TIMEOUT_MS`](#interface-CONNECT_TIMEOUT_MS) | constant | ×1 | ×1 | Suites start the engine themselves; allow a slow adapter to connect. | `src/conformance/subject.ts:18` |
| [`ReportedContextUsage`](#interface-ReportedContextUsage) | type | ×1 | ×1 | Token counts a harness reports for the parts of its context that a `ContextBreakdown` names. | `src/conformance/subject.ts:122-135` |
| [`ReportedRow`](#interface-ReportedRow) | type | ×0 | ×0 | A named token count a harness reports inside a part. | `src/conformance/subject.ts:119` |
| [`ScenarioFold`](#interface-ScenarioFold) | type | ×0 | ×0 | A fold the `foldContext` scenario makes. | `src/conformance/subject.ts:107-116` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `src/conformance/subject.ts:145-193` · type · ×30 files · ×47 uses

```ts
export type ConformanceSubject
```

<a id="interface-useEngine"></a>

**`useEngine`** · `src/conformance/subject.ts:199-211` · function · ×29 files · ×32 uses

```ts
export function useEngine(subject: ConformanceSubject): () => Engine
```

Connects once before the enclosing `describe`'s tests and closes after them.
Call inside a `describe`; read the engine from the returned getter inside tests.

<a id="interface-useHarnessCapabilities"></a>

**`useHarnessCapabilities`** · `src/conformance/subject.ts:217-231` · function · ×23 files · ×23 uses

```ts
export function useHarnessCapabilities(
  subject: ConformanceSubject,
  engine: () => Engine,
): () => ReadonlySet<Capability>
```

Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.
Call inside a `describe`, after `useEngine`; read the set from the returned getter inside tests.

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `src/conformance/subject.ts:41-104` · type · ×6 files · ×7 uses

```ts
export type ConformanceScenarios
```

The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that turn.

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `src/conformance/subject.ts:138-143` · type · ×3 files · ×5 uses

```ts
export type LoadedDefinition
```

What a fake harness process reports of its own start.

<a id="interface-transcriptWhen"></a>

**`transcriptWhen`** · `src/conformance/subject.ts:24-38` · function · ×2 files · ×3 uses

```ts
export async function transcriptWhen(
  engine: Engine,
  session: SessionId,
  isComplete: (items: TranscriptItem[]) => boolean,
): Promise<TranscriptItem[]>
```

The session's transcript once `isComplete` holds for it; items and their outputs land after the turn ends.

<a id="interface-CONNECT_TIMEOUT_MS"></a>

**`CONNECT_TIMEOUT_MS`** · `src/conformance/subject.ts:18` · constant · ×1 files · ×1 uses

```ts
export const CONNECT_TIMEOUT_MS
```

Suites start the engine themselves; allow a slow adapter to connect.

<a id="interface-ReportedContextUsage"></a>

**`ReportedContextUsage`** · `src/conformance/subject.ts:122-135` · type · ×1 files · ×1 uses

```ts
export type ReportedContextUsage
```

Token counts a harness reports for the parts of its context that a `ContextBreakdown` names.

<a id="interface-ReportedRow"></a>

**`ReportedRow`** · `src/conformance/subject.ts:119` · type · ×0 files · ×0 uses

```ts
export type ReportedRow
```

A named token count a harness reports inside a part.

<a id="interface-ScenarioFold"></a>

**`ScenarioFold`** · `src/conformance/subject.ts:107-116` · type · ×0 files · ×0 uses

```ts
export type ScenarioFold
```

A fold the `foldContext` scenario makes.
