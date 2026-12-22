# `src/conformance`

The bun:test suites an engine adapter must pass, run against a ConformanceSubject through the Engine contract only.

Each file registers one suite (turns, events, transcript, checkpoints, run hooks, and so on); index.ts registers all of them unconditionally and each test skips itself by returning early when the subject's harness (as the engine lists it) does not declare the capability. subject.ts defines the subject: the harness, model, a workspace factory, scenario texts that make a fake harness play a turn shape, and per-capability extras; it also holds helpers every suite shares (the engine connection, the on-demand event reader). An adapter's own tests (for example the t3 rig under test/t3) build a subject and call runConformance.

## Boundaries

- Must not import any adapter or engine type: only the Engine contract, the subject and harness-bridge's public entries (roles, tools)
- Consumed by adapter test rigs through the harness-bridge/conformance entry

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`browser.ts`](conformance/browser.ts.md)                   | Conformance suite: the stream of the browser a session's agent drives. |
| [`capabilities.ts`](conformance/capabilities.ts.md)         | Conformance suite: every operation gated by an undeclared capability rejects unsupported with that capability. |
| [`checkpoints.ts`](conformance/checkpoints.ts.md)           | Conformance suite for checkpoints, rewind, fork and diff over file-writing turns. |
| [`commands.ts`](conformance/commands.ts.md)                 | Conformance suite: listing and running a session's harness commands; runs only when the subject's harness declares… |
| [`contextBreakdown.ts`](conformance/contextBreakdown.ts.md) | Conformance suite: `contextBreakdown` splits a session's used tokens into the parts of its agent definition and the… |
| [`contextEdits.ts`](conformance/contextEdits.ts.md)         | Conformance suite for context_folded and context_pruned items, live and stored. |
| [`contextInjection.ts`](conformance/contextInjection.ts.md) | Conformance suite: context blocks reach the prompt at a turn start and with a steer; user items show only sent text. |
| [`contextUsage.ts`](conformance/contextUsage.ts.md)         | Conformance suite: `contextUsage` answers zero tokens before any turn and used tokens after one, the session's event… |
| [`definitions.ts`](conformance/definitions.ts.md)           | Conformance suite: a session's harness starts with exactly the agent definition it was created from. |
| [`dialogs.ts`](conformance/dialogs.ts.md)                   | Conformance suite: extension dialogs. A dialog the harness asks arrives as `dialog.requested`, is listed by… |
| [`events.ts`](conformance/events.ts.md)                     | Conformance suite for live and resumable event streams in session and all scopes. |
| [`harnesses.ts`](conformance/harnesses.ts.md)               | Conformance suite: the engine lists the subject's harness with the subject's model, and no listed harness declares a… |
| [`index.ts`](conformance/index.ts.md)                       | Public entry that registers every conformance suite against one ConformanceSubject. |
| [`injectedContext.ts`](conformance/injectedContext.ts.md)   | Conformance suite: injecting context for a session's agent (`injectContext`, `idleContext`). Not to be confused with… |
| [`modelSwitch.ts`](conformance/modelSwitch.ts.md)           | Conformance suite: changing a session's model and thinking level with `setModel`; runs only when the subject's harness… |
| [`notices.ts`](conformance/notices.ts.md)                   | Conformance suite: a harness notice is a notice item, live and stored, never a native item. |
| [`pendingMessages.ts`](conformance/pendingMessages.ts.md)   | Conformance suite for pendingMessages and pending.updated events of queued follow-ups and held steers. |
| [`removeTurn.ts`](conformance/removeTurn.ts.md)             | Conformance suite for removeTurn on a harness declaring checkpoints. |
| [`runHooks.ts`](conformance/runHooks.ts.md)                 | Conformance suite for run hooks: onRunEnd, onUsage, attachHooks and beforeTool path guarding. |
| [`sessionDeletion.ts`](conformance/sessionDeletion.ts.md)   | Conformance suite for deleteSession on a running session with a written file and an optional fork. |
| [`sessionImport.ts`](conformance/sessionImport.ts.md)       | Conformance suite for importNative: idle session on a copy, turns continue on it, given file unchanged. |
| [`sessionListing.ts`](conformance/sessionListing.ts.md)     | Conformance suite: `list` (order, paging, filters), `archive` and `pin` (flags in `getSession` and `list`) and `search`… |
| [`sessionResync.ts`](conformance/sessionResync.ts.md)       | Conformance suite for resyncNative on imported sessions. |
| [`setAgent.ts`](conformance/setAgent.ts.md)                 | Conformance suite: replacing a session's agent definition (`setAgent`). |
| [`statusItems.ts`](conformance/statusItems.ts.md)           | Conformance suite: `status` items a harness declaring `statusItems` emits, live and in the transcript. A key's first… |
| [`structuredOutput.ts`](conformance/structuredOutput.ts.md) | Conformance suite: a turn sent with an output schema ends with the typed value, or fails `output_invalid` /… |
| [`subagents.ts`](conformance/subagents.ts.md)               | Conformance suite: a harness's own subagent shows in the spawning session as a `subagent` item, in the stored… |
| [`subject.ts`](conformance/subject.ts.md)                   | Describes what a conformance suite runs against and shares the per-suite engine connection and event reader. |
| [`toolServer.ts`](conformance/toolServer.ts.md)             | Conformance suite for the tool server kit end to end: role-granted MCP tools, refusal, wake and UI-only output. |
| [`transcript.ts`](conformance/transcript.ts.md)             | Conformance suite: `transcript` reads a session's items oldest first with their turns, tool calls paired with their… |
| [`turnControl.ts`](conformance/turnControl.ts.md)           | Conformance suite for interrupt, send during a turn, steer and queue deliveries. |
| [`turns.ts`](conformance/turns.ts.md)                       | Conformance suite: one turn runs end to end on a fresh session, and the session summary reads as the contract says. A… |
| [`usage.ts`](conformance/usage.ts.md)                       | Conformance suite: the subscription meters of a harness; runs only when the subject's harness declares `usage`. |
