# `src/t3/engine.ts`

The Engine implementation on the t3 fork: each operation as calls on one wire connection.

Delegates operation groups to sibling modules and owns session creation (project ensure, agent definition PUT, launch, wait for workspace record, hook registration) and the assembly of engine-wide and per-harness capabilities from the groups' declarations.

Consumes:
- Wire (src/t3/wire.ts) calls: server.getConfig, orchestration.launchThread, orchestration.getThreadProjection, projects.mutate
- HTTP GET /api/orchestration/shell for the project list
- ThreadDefinitions and translateDefinition from agentDefinition.ts
- Each group module's CAPABILITIES and optional UNPROVEN_CAPABILITIES_BY_HARNESS, runHooks.ts and injectedContext.ts among them
- runHooks.ts: RunHookRegistry, requireHookSupport, toolGateOf, gatedAgent, runtimeModeFor, attachHooks

Provides:
- T3Engine class implementing Engine
- harnesses(): provider instances that are enabled and installed, each with capabilitiesOfHarness
- importNative delegates to nativeImport.ts, handing it capabilitiesOfHarness, this connection's ThreadDefinitions and projectFor
- resyncNative delegates to nativeImport.ts with capabilitiesOfHarness
- usage, setModel, commands, runCommand, pendingDialogs, answerDialog, deleteSession, browser, pendingMessages, removeTurn, injectContext delegate as group.operation(wire, capabilitiesOfHarness, ...args)
- setAgent delegates to sessionSetup.ts with the wire and this connection's ThreadDefinitions (no capability)
- contextBreakdown delegates to contextBreakdown.ts with capabilitiesOfHarness and this connection's ThreadDefinitions
- rewind passes its restoreFiles option through to checkpoints.rewind
- attachHooks delegates to runHooks.ts with this connection's RunHookRegistry

Invariants:
- A session is a thread launched with workspaceStrategy existing_worktree, so its worktreePath is the workspace verbatim
- Only bare harnesses (pi-bare, claude-bare, codex-bare) get capabilities; every other harness gets none
- A bare harness declares every group capability except the union of the groups' UNPROVEN_CAPABILITIES_BY_HARNESS for it; declaring one needs no edit here
- projectFor is the only code that finds or creates a workspace's project, for createSession and importNative alike
- createSession checks hook support (beforeTool needs toolHooks; on Claude also gateable alsoTools) first, then adds the session's tool gate to the agent (gatedAgent, by harness; Claude's agent stays unchanged) and translates the definition (reading its context files) before the workspace check and before anything is sent
- createSession PUTs the definition with the session's tool gate (toolGateOf(hooks)), so setAgent can rebuild it
- The launch's runtimeMode comes from runtimeModeFor: approval-required with beforeTool, full-access otherwise
- createSession registers hooks only after the workspace is recorded; the registration resolves once the session's thread snapshot is applied
- One RunHookRegistry per T3Engine: deleteSession unregisters the session's hooks before deleting, close unregisters all before closing the wire

Facts:
- projectFor (private) finds a project by exact workspaceRoot string match in the shell snapshot, else creates it with projects.mutate type project.create
- answerSecret rejects unsupported here

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/agentDefinition.ts`](agentDefinition.ts.md)
- [`src/t3/browser.ts`](browser.ts.md)
- [`src/t3/checkpoints.ts`](checkpoints.ts.md)
- [`src/t3/commands.ts`](commands.ts.md)
- [`src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/events.ts`](events.ts.md)
- [`src/t3/injectedContext.ts`](injectedContext.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/modelSelection.ts`](modelSelection.ts.md)
- [`src/t3/nativeImport.ts`](nativeImport.ts.md)
- [`src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`src/t3/removeTurn.ts`](removeTurn.ts.md)
- [`src/t3/runHooks.ts`](runHooks.ts.md)
- [`src/t3/sessionDeletion.ts`](sessionDeletion.ts.md)
- [`src/t3/sessionListing.ts`](sessionListing.ts.md)
- [`src/t3/sessionSetup.ts`](sessionSetup.ts.md)
- [`src/t3/statusItems.ts`](statusItems.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcript.ts`](transcript.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/usage.ts`](usage.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`T3Engine`](#interface-T3Engine) | class | ×1 | ×1 |  | `src/t3/engine.ts:167-446` |

<a id="interface-T3Engine"></a>

**`T3Engine`** · `src/t3/engine.ts:167-446` · class · ×1 files · ×1 uses

```ts
export class T3Engine implements Engine
```
