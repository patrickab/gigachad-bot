# `packages/harness-bridge/src/conformance`

?

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`browser.ts`](conformance/browser.ts.md)                   | Conformance suite: the stream of the browser a session's agent drives. |
| [`capabilities.ts`](conformance/capabilities.ts.md)         | Conformance suite: a capability the subject's harness does not declare (as `harnesses()` lists it) makes every… |
| [`checkpoints.ts`](conformance/checkpoints.ts.md)           | Conformance suite: `checkpoints`, `rewind`, `fork` and `diff` on sessions whose turns write files to the workspace. One… |
| [`commands.ts`](conformance/commands.ts.md)                 | Conformance suite: listing and running a session's harness commands; runs only when the subject's harness declares… |
| [`contextBreakdown.ts`](conformance/contextBreakdown.ts.md) | Conformance suite: `contextBreakdown` splits a session's used tokens into the parts of its agent definition and the… |
| [`contextEdits.ts`](conformance/contextEdits.ts.md)         | Conformance suite: `context_pruned` and `context_folded` items of a harness declaring `contextPrune` / `contextFold`,… |
| [`contextInjection.ts`](conformance/contextInjection.ts.md) | Conformance suite: a turn's context blocks reach the harness's prompt, at a turn's start and with a steer into a… |
| [`contextUsage.ts`](conformance/contextUsage.ts.md)         | Conformance suite: `contextUsage` answers zero tokens before any turn and used tokens after one, the session's event… |
| [`definitions.ts`](conformance/definitions.ts.md)           | Conformance suite: a session's harness starts with exactly the agent definition it was created from. |
| [`dialogs.ts`](conformance/dialogs.ts.md)                   | Conformance suite: extension dialogs. A dialog the harness asks arrives as `dialog.requested`, is listed by… |
| [`events.ts`](conformance/events.ts.md)                     | Conformance suite: live, resumable `events` for both scopes. Turn events and status changes of a turn arrive live, a… |
| [`harnesses.ts`](conformance/harnesses.ts.md)               | Conformance suite: the engine lists the subject's harness with the subject's model, and no listed harness declares a… |
| [`index.ts`](conformance/index.ts.md)                       | Entry `harness-bridge/conformance`: registers the `bun:test` suites an engine adapter must pass to be compatible. Each… |
| [`injectedContext.ts`](conformance/injectedContext.ts.md)   | Conformance suite: injecting context for a session's agent (`injectContext`, `idleContext`). Not to be confused with… |
| [`modelSwitch.ts`](conformance/modelSwitch.ts.md)           | Conformance suite: changing a session's model and thinking level with `setModel`; runs only when the subject's harness… |
| [`notices.ts`](conformance/notices.ts.md)                   | Conformance suite: a notice a harness raises in a turn is a `notice` item, live and in the transcript, never a `native`… |
| [`pendingMessages.ts`](conformance/pendingMessages.ts.md)   | Conformance suite: `pendingMessages` and the `pending.updated` events of a harness declaring `steer` or `queue`. |
| [`removeTurn.ts`](conformance/removeTurn.ts.md)             | Conformance suite: `removeTurn` on a harness declaring `checkpoints`. One session runs three file-writing turns; its… |
| [`runHooks.ts`](conformance/runHooks.ts.md)                 | Conformance suite: run hooks (`createSession`'s `hooks`, `attachHooks`) on every subject. `onRunEnd` is checked against… |
| [`sessionDeletion.ts`](conformance/sessionDeletion.ts.md)   | Conformance suite: `deleteSession` on a session with a running turn, a written workspace file and (with `fork`) a fork.… |
| [`sessionImport.ts`](conformance/sessionImport.ts.md)       | Conformance suite: `importNative` turns a native session file of the subject's harness into an idle session that… |
| [`sessionListing.ts`](conformance/sessionListing.ts.md)     | Conformance suite: `list` (order, paging, filters), `archive` and `pin` (flags in `getSession` and `list`) and `search`… |
| [`sessionResync.ts`](conformance/sessionResync.ts.md)       | Conformance suite: `resyncNative` appends to an idle session made by `importNative` the exchanges written to its… |
| [`setAgent.ts`](conformance/setAgent.ts.md)                 | Conformance suite: replacing a session's agent definition (`setAgent`). |
| [`statusItems.ts`](conformance/statusItems.ts.md)           | Conformance suite: `status` items a harness declaring `statusItems` emits, live and in the transcript. A key's first… |
| [`structuredOutput.ts`](conformance/structuredOutput.ts.md) | Conformance suite: a turn sent with an output schema ends with the typed value, or fails `output_invalid` /… |
| [`subagents.ts`](conformance/subagents.ts.md)               | Conformance suite: a harness's own subagent shows in the spawning session as a `subagent` item, in the stored… |
| [`subject.ts`](conformance/subject.ts.md)                   | What a conformance suite is run against, plus the engine connection and event reader every suite file shares. |
| [`toolServer.ts`](conformance/toolServer.ts.md)             | Conformance suite: the tool server kit end to end through an engine. A session started with `runRole` from a role whose… |
| [`transcript.ts`](conformance/transcript.ts.md)             | Conformance suite: `transcript` reads a session's items oldest first with their turns, tool calls paired with their… |
| [`turnControl.ts`](conformance/turnControl.ts.md)           | Conformance suite: `interrupt`, `send` while a turn runs, `steer` and `queue`. Busy turns come from… |
| [`turns.ts`](conformance/turns.ts.md)                       | Conformance suite: one turn runs end to end on a fresh session, and the session summary reads as the contract says. A… |
| [`usage.ts`](conformance/usage.ts.md)                       | Conformance suite: the subscription meters of a harness; runs only when the subject's harness declares `usage`. |
