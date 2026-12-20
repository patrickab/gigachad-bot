# `src/conformance/subject.ts`

Describes what a conformance suite runs against and shares the per-suite engine connection.

Suites use only the Engine contract. The subject gives harness, model, a workspace factory, scenario texts, tool names and, per capability, the extra facts or hooks its suite needs (native session files, commands, usage meters, opening a browser).

Consumes:
- Engine contract types

Provides:
- ConformanceSubject, ConformanceScenarios, LoadedDefinition, useEngine, useHarnessCapabilities
- LoadedDefinition.instructions: one text holding the system prompt and each context file's labelled <project_instructions path="..."> block as the model gets them, plus skill names and MCP server names
- Optional scenarios listServerTools and callServerTool; the tool server suite runs only when a subject has both
- Optional scenarios askDialog (needed with dialogs) and spawnSubagent (needed with subagents)
- Optional nativeSession (write a native file for a workspace, find the file an imported session continues on); required when the harness declares importSessions
- readsPiExtras (optional): whether the subject's harness takes PiExtras as extras; the definitions suite then checks invalid agentDirEntries are refused
- reportsTurnUsage: whether completed turns carry token counts; when false their usage must be null
- Optional commands {turnStarting, turnless} (needed with commands) and usageMeters (needed with usage)
- Optional openBrowser(session): makes a browser run for the session as its agent would; required when the harness declares browser

Invariants:
- Suites gate on the capabilities harnesses() lists for the subject's harness
- nativeSession.write puts the file outside the engine's own store
- readsPiExtras is declared by the subject, never inferred from harness id or extras

## Directory

- [`src/conformance/`](../conformance.md)

## Imported by

- [`src/conformance/browser.ts`](browser.ts.md)
- [`src/conformance/capabilities.ts`](capabilities.ts.md)
- [`src/conformance/checkpoints.ts`](checkpoints.ts.md)
- [`src/conformance/commands.ts`](commands.ts.md)
- [`src/conformance/contextInjection.ts`](contextInjection.ts.md)
- [`src/conformance/contextUsage.ts`](contextUsage.ts.md)
- [`src/conformance/definitions.ts`](definitions.ts.md)
- [`src/conformance/dialogs.ts`](dialogs.ts.md)
- [`src/conformance/events.ts`](events.ts.md)
- [`src/conformance/harnesses.ts`](harnesses.ts.md)
- [`src/conformance/index.ts`](index.ts.md)
- [`src/conformance/modelSwitch.ts`](modelSwitch.ts.md)
- [`src/conformance/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/conformance/sessionImport.ts`](sessionImport.ts.md)
- [`src/conformance/sessionListing.ts`](sessionListing.ts.md)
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
| [`ConformanceSubject`](#interface-ConformanceSubject) | type | ×22 | ×35 |  | `src/conformance/subject.ts:64-100` |
| [`useEngine`](#interface-useEngine) | function | ×21 | ×22 | Connects once before the enclosing `describe`'s tests and closes after them. Call inside a `describe`; read the engine… | `src/conformance/subject.ts:106-118` |
| [`useHarnessCapabilities`](#interface-useHarnessCapabilities) | function | ×16 | ×16 | Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.… | `src/conformance/subject.ts:124-138` |
| [`ConformanceScenarios`](#interface-ConformanceScenarios) | type | ×4 | ×5 | The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that… | `src/conformance/subject.ts:20-54` |
| [`LoadedDefinition`](#interface-LoadedDefinition) | type | ×3 | ×5 | What a fake harness process reports of its own start. | `src/conformance/subject.ts:57-62` |
| [`CONNECT_TIMEOUT_MS`](#interface-CONNECT_TIMEOUT_MS) | constant | ×1 | ×1 | Suites start the engine themselves; allow a slow adapter to connect. | `src/conformance/subject.ts:17` |

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `src/conformance/subject.ts:64-100` · type · ×22 files · ×35 uses

```ts
export type ConformanceSubject
```

<a id="interface-useEngine"></a>

**`useEngine`** · `src/conformance/subject.ts:106-118` · function · ×21 files · ×22 uses

```ts
export function useEngine(subject: ConformanceSubject): () => Engine
```

Connects once before the enclosing `describe`'s tests and closes after them.
Call inside a `describe`; read the engine from the returned getter inside tests.

<a id="interface-useHarnessCapabilities"></a>

**`useHarnessCapabilities`** · `src/conformance/subject.ts:124-138` · function · ×16 files · ×16 uses

```ts
export function useHarnessCapabilities(
  subject: ConformanceSubject,
  engine: () => Engine,
): () => ReadonlySet<Capability>
```

Reads the capabilities `engine().harnesses()` lists for `subject.harness` once before the enclosing `describe`'s tests.
Call inside a `describe`, after `useEngine`; read the set from the returned getter inside tests.

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `src/conformance/subject.ts:20-54` · type · ×4 files · ×5 uses

```ts
export type ConformanceScenarios
```

The text of one user message per turn shape; sent as `[{ type: "text", text }]` it makes the subject's harness run that turn.

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `src/conformance/subject.ts:57-62` · type · ×3 files · ×5 uses

```ts
export type LoadedDefinition
```

What a fake harness process reports of its own start.

<a id="interface-CONNECT_TIMEOUT_MS"></a>

**`CONNECT_TIMEOUT_MS`** · `src/conformance/subject.ts:17` · constant · ×1 files · ×1 uses

```ts
export const CONNECT_TIMEOUT_MS
```

Suites start the engine themselves; allow a slow adapter to connect.
