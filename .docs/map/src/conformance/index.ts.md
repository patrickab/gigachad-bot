# `src/conformance/index.ts`

Public entry that registers every conformance suite against one ConformanceSubject.

Consumes:
- ConformanceSubject from subject.ts
- one register*Suite function per suite file

Provides:
- runConformance(subject): registers 31 suites unconditionally, in this order: harnesses, turns, capabilities, turnControl, events, transcript, sessionListing, sessionImport, sessionResync, checkpoints, contextUsage, definitions, structuredOutput, contextInjection, toolServer, modelSwitch, commands, dialogs, sessionDeletion, usage, subagents, browser, statusItems, notices, contextEdits, pendingMessages, removeTurn, contextBreakdown, runHooks, setAgent, injectedContext
- type re-exports ConformanceScenarios, ConformanceSubject, LoadedDefinition

Invariants:
- No suite is skipped at registration here; capability gating happens inside each suite's tests
- toolServer registers nothing for subjects without scenarios listServerTools and callServerTool; setAgent and injectedContext register no test yet

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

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
- [`src/conformance/subject.ts`](subject.ts.md)
- [`src/conformance/toolServer.ts`](toolServer.ts.md)
- [`src/conformance/transcript.ts`](transcript.ts.md)
- [`src/conformance/turnControl.ts`](turnControl.ts.md)
- [`src/conformance/turns.ts`](turns.ts.md)
- [`src/conformance/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceScenarios`](subject.ts.md#interface-ConformanceScenarios) | re-export | ×0 | ×0 | from src/conformance/subject.ts | `src/conformance/index.ts:37` |
| [`ConformanceSubject`](subject.ts.md#interface-ConformanceSubject) | re-export | ×0 | ×0 | from src/conformance/subject.ts | `src/conformance/index.ts:37` |
| [`LoadedDefinition`](subject.ts.md#interface-LoadedDefinition) | re-export | ×0 | ×0 | from src/conformance/subject.ts | `src/conformance/index.ts:37` |
| [`runConformance`](#interface-runConformance) | function | ×0 | ×0 |  | `src/conformance/index.ts:39-71` |

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `src/conformance/index.ts:37` · re-export · ×0 files · ×0 uses

Defined in [`src/conformance/subject.ts`](subject.ts.md#interface-ConformanceScenarios)

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `src/conformance/index.ts:37` · re-export · ×0 files · ×0 uses

Defined in [`src/conformance/subject.ts`](subject.ts.md#interface-ConformanceSubject)

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `src/conformance/index.ts:37` · re-export · ×0 files · ×0 uses

Defined in [`src/conformance/subject.ts`](subject.ts.md#interface-LoadedDefinition)

<a id="interface-runConformance"></a>

**`runConformance`** · `src/conformance/index.ts:39-71` · function · ×0 files · ×0 uses

```ts
export function runConformance(subject: ConformanceSubject): void
```
