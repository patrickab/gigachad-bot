# `packages/harness-bridge/src/conformance/index.ts`

Entry `harness-bridge/conformance`: registers the `bun:test` suites an engine adapter must pass to be compatible. Each…

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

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
- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)
- [`packages/harness-bridge/src/conformance/toolServer.ts`](toolServer.ts.md)
- [`packages/harness-bridge/src/conformance/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/conformance/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/conformance/turns.ts`](turns.ts.md)
- [`packages/harness-bridge/src/conformance/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConformanceScenarios`](subject.ts.md#interface-ConformanceScenarios) | re-export | ×0 | ×0 | from packages/harness-bridge/src/conformance/subject.ts | `packages/harness-bridge/src/conformance/index.ts:37` |
| [`ConformanceSubject`](subject.ts.md#interface-ConformanceSubject) | re-export | ×0 | ×0 | from packages/harness-bridge/src/conformance/subject.ts | `packages/harness-bridge/src/conformance/index.ts:37` |
| [`LoadedDefinition`](subject.ts.md#interface-LoadedDefinition) | re-export | ×0 | ×0 | from packages/harness-bridge/src/conformance/subject.ts | `packages/harness-bridge/src/conformance/index.ts:37` |
| [`runConformance`](#interface-runConformance) | function | ×0 | ×0 |  | `packages/harness-bridge/src/conformance/index.ts:39-71` |

<a id="interface-ConformanceScenarios"></a>

**`ConformanceScenarios`** · `packages/harness-bridge/src/conformance/index.ts:37` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md#interface-ConformanceScenarios)

<a id="interface-ConformanceSubject"></a>

**`ConformanceSubject`** · `packages/harness-bridge/src/conformance/index.ts:37` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md#interface-ConformanceSubject)

<a id="interface-LoadedDefinition"></a>

**`LoadedDefinition`** · `packages/harness-bridge/src/conformance/index.ts:37` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md#interface-LoadedDefinition)

<a id="interface-runConformance"></a>

**`runConformance`** · `packages/harness-bridge/src/conformance/index.ts:39-71` · function · ×0 files · ×0 uses

```ts
export function runConformance(subject: ConformanceSubject): void
```
