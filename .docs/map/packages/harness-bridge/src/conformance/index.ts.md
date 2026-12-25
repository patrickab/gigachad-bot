# `packages/harness-bridge/src/conformance/index.ts`

The conformance test kit: registers every test suite an engine adapter must pass to count as compatible.
Entry: `harness-bridge/conformance`: the test kit an engine adapter's own tests run

An engine adapter connects a coding agent (a harness) to harness-bridge. Its tests call this kit with a description of the adapter, the subject, and get the suites registered under its name in bun's test runner.

Consumes:
- A conformance subject: how to connect, which harness and model to use, fresh workspaces and the messages that trigger each turn shape

Provides:
- One call that registers all suites for a subject, the tool server suite only when the subject has both of its scenarios
- The subject's types, for adapters that describe themselves

Invariants:
- A suite file runs only when it is registered here

Facts:
- Suites skip what the subject's harness does not declare, and some skip a declared capability whose optional scenario is missing, so a passing run does not prove every declared capability
- The tool server suite reaches beyond the engine contract: it also uses `runRole` and `harness-bridge/tools`

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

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
- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)
- [`packages/harness-bridge/src/conformance/toolServer.ts`](toolServer.ts.md)
- [`packages/harness-bridge/src/conformance/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/conformance/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/conformance/turns.ts`](turns.ts.md)
- [`packages/harness-bridge/src/conformance/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceScenarios`](subject.ts.md#interface-ConformanceScenarios) | re-export | ×0 | ×0 | from packages/harness-bridge/src/conformance/subject.ts | `packages/harness-bridge/src/conformance/index.ts:36` |
| [`ConformanceSubject`](subject.ts.md#interface-ConformanceSubject) | re-export | ×0 | ×0 | from packages/harness-bridge/src/conformance/subject.ts | `packages/harness-bridge/src/conformance/index.ts:36` |
| [`LoadedDefinition`](subject.ts.md#interface-LoadedDefinition) | re-export | ×0 | ×0 | from packages/harness-bridge/src/conformance/subject.ts | `packages/harness-bridge/src/conformance/index.ts:36` |
| [`runConformance`](#interface-runConformance) | function | ×0 | ×0 |  | `packages/harness-bridge/src/conformance/index.ts:38-69` |

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `packages/harness-bridge/src/conformance/index.ts:36` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md#interface-ConformanceScenarios)

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `packages/harness-bridge/src/conformance/index.ts:36` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md#interface-ConformanceSubject)

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `packages/harness-bridge/src/conformance/index.ts:36` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md#interface-LoadedDefinition)

<a id="interface-runConformance"></a>

**`runConformance`** · `packages/harness-bridge/src/conformance/index.ts:38-69` · function · ×0 files · ×0 uses

```ts
export function runConformance(subject: ConformanceSubject): void
```
