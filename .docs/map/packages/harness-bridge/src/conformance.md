# `packages/harness-bridge/src/conformance`

Shared test kit that every engine adapter must pass to prove it runs coding agents as harness-bridge promises.

An engine adapter connects a coding agent, called a harness, to harness-bridge. The kit holds all adapters to the same behaviour, so that applications can rely on it whichever harness runs a session.

An adapter's own tests pass in a subject: how to connect, which harness and model to use, and messages that make the harness, typically a fake one, play a given turn such as a slow reply or a failing tool call. The kit then registers one suite per topic, each with engine connections of its own. Suites check a feature that has a capability only where the harness declares it, except notices, which are checked wherever the subject has their scenario, and one suite checks that operations behind missing capabilities are refused. When a declared capability's optional scenario is missing from the subject, some suites fail and others skip silently, so a passing run does not prove every declared capability.

## Boundaries

- Imports no adapter: suites reach one only through the subject it supplies, whose `readsPiExtras` turns on the checks of Pi's own `extras`
- Suites keep to the engine contract; only the tool server suite also uses role running and the tool server kit

## Where to change

- Add a suite for a new topic: `packages/harness-bridge/src/conformance/index.ts`, `packages/harness-bridge/src/conformance/subject.ts`
- Add a capability to the engine contract: `packages/harness-bridge/src/conformance/capabilities.ts`
- Add a scenario an adapter must play, or a helper several suites share: `packages/harness-bridge/src/conformance/subject.ts`
- Change how an agent definition reaches the harness, or which definitions are refused: `packages/harness-bridge/src/conformance/definitions.ts`, `packages/harness-bridge/src/conformance/setAgent.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`btw.ts`](conformance/btw.ts.md)                           | Conformance tests that asking an agent a side question or for a handoff leaves its conversation unchanged. |
| [`capabilities.ts`](conformance/capabilities.ts.md)         | Conformance tests that operations a harness does not support are refused as unsupported, naming the capability. |
| [`checkpoints.ts`](conformance/checkpoints.ts.md)           | Conformance tests for checkpoints: listing them, rewinding a session to one, and forking a session. |
| [`commands.ts`](conformance/commands.ts.md)                 | Conformance tests for listing and running a harness's own slash commands in a session. |
| [`contextBreakdown.ts`](conformance/contextBreakdown.ts.md) | Conformance tests for how a session's used context tokens are split into prompt, tools, skills and conversation. |
| [`contextEdits.ts`](conformance/contextEdits.ts.md)         | Conformance tests for transcript entries recording that a harness folded or pruned its context. |
| [`contextUsage.ts`](conformance/contextUsage.ts.md)         | Conformance tests for how many context tokens a session uses, read on demand and announced live. |
| [`definitions.ts`](conformance/definitions.ts.md)           | Conformance tests that a session's harness starts with the agent definition it was created from. |
| [`dialogs.ts`](conformance/dialogs.ts.md)                   | Conformance tests for questions a harness extension asks the user: asking, answering, cancelling, replaying. |
| [`events.ts`](conformance/events.ts.md)                     | Conformance tests for the live event stream: order, resuming from a cursor, and ending cleanly. |
| [`harnesses.ts`](conformance/harnesses.ts.md)               | Conformance tests for the engine's list of available harnesses, their models and capabilities. |
| [`index.ts`](conformance/index.ts.md)                       | The conformance test kit: registers every test suite an engine adapter must pass to count as compatible. |
| [`injectedContext.ts`](conformance/injectedContext.ts.md)   | Conformance tests for adding context to a session's agent that is not a user message. |
| [`modelRequests.ts`](conformance/modelRequests.ts.md)       | Conformance suite: model requests (`modelRequests`) on a harness with the capability; `capabilities.ts` checks the… |
| [`modelSwitch.ts`](conformance/modelSwitch.ts.md)           | Conformance tests for changing a session's model and thinking level, also while a turn runs. |
| [`notices.ts`](conformance/notices.ts.md)                   | Conformance tests that a warning, error or info notice from a harness shows as a notice in the transcript. |
| [`pendingMessages.ts`](conformance/pendingMessages.ts.md)   | Conformance tests for messages waiting to be read: queued follow-ups and steers sent into a running turn. |
| [`removeTurn.ts`](conformance/removeTurn.ts.md)             | Conformance tests for removing a turn, and every later one, from a session. |
| [`resourceUsage.ts`](conformance/resourceUsage.ts.md)       | Conformance suite: resource usage (`resourceUsage`) on a harness with the capability; `capabilities.ts` checks the… |
| [`runHooks.ts`](conformance/runHooks.ts.md)                 | Conformance tests for callbacks on a run: at its end, on token usage and before tool calls that can write. |
| [`sessionDeletion.ts`](conformance/sessionDeletion.ts.md)   | Conformance tests for deleting a session while a turn runs, and what must survive the deletion. |
| [`sessionListing.ts`](conformance/sessionListing.ts.md)     | Conformance tests for finding sessions: listing, paging, filtering, archiving, pinning and searching. |
| [`setAgent.ts`](conformance/setAgent.ts.md)                 | Conformance tests for replacing the agent definition of an existing session. |
| [`statusItems.ts`](conformance/statusItems.ts.md)           | Conformance tests for the status lines a harness sets, changes and clears in a session. |
| [`stepHooks.ts`](conformance/stepHooks.ts.md)               | Conformance suite: the step hook (`RunHooks.afterStep`) on a harness with the capability `stepHooks`; `capabilities.ts`… |
| [`structuredOutput.ts`](conformance/structuredOutput.ts.md) | Conformance tests for turns that must answer with JSON matching a given schema. |
| [`subject.ts`](conformance/subject.ts.md)                   | Defines what an engine adapter must supply to be conformance-tested, plus helpers all the suites share. |
| [`toolServer.ts`](conformance/toolServer.ts.md)             | Conformance tests that tools served by harness-bridge work end to end from inside an agent session. |
| [`transcript.ts`](conformance/transcript.ts.md)             | Conformance tests for reading a session's stored conversation: order, tool results, ids and paging. |
| [`turnControl.ts`](conformance/turnControl.ts.md)           | Conformance tests for controlling a running turn: interrupting, steering into it and queueing behind it. |
| [`turns.ts`](conformance/turns.ts.md)                       | Conformance tests for turns run to their end: their result, their token usage and the session's state afterwards. |
| [`usage.ts`](conformance/usage.ts.md)                       | Conformance tests for a harness's subscription meters, the readings of how much of a plan is used. |

## Entry points

- [`packages/harness-bridge/src/conformance/index.ts`](conformance/index.ts.md) — `harness-bridge/conformance`: the test kit an engine adapter's own tests run
