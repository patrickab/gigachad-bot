# `src/conformance`

?

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`capabilities.ts`](conformance/capabilities.ts.md)     | Conformance suite: a capability the engine does not declare makes every operation it gates reject `unsupported` with… |
| [`checkpoints.ts`](conformance/checkpoints.ts.md)       | Conformance suite: `checkpoints`, `rewind`, `fork` and `diff` on sessions whose turns write files to the workspace. One… |
| [`contextUsage.ts`](conformance/contextUsage.ts.md)     | Conformance suite: `contextUsage` answers zero tokens before any turn and used tokens after one, the session's event… |
| [`events.ts`](conformance/events.ts.md)                 | Conformance suite: live, resumable `events` for both scopes. Turn events and status changes of a turn arrive live, a… |
| [`harnesses.ts`](conformance/harnesses.ts.md)           | Conformance suite: the engine lists the subject's harness with the subject's model. |
| [`index.ts`](conformance/index.ts.md)                   | Entry `harness-bridge/conformance`: registers the `bun:test` suites an engine adapter must pass to be compatible. Each… |
| [`sessionListing.ts`](conformance/sessionListing.ts.md) | Conformance suite: `list` (order, paging, filters), `archive` and `pin` (flags in `getSession` and `list`) and `search`… |
| [`subject.ts`](conformance/subject.ts.md)               | What a conformance suite is run against, and the per-suite engine connection every suite file shares. Suites use only… |
| [`transcript.ts`](conformance/transcript.ts.md)         | Conformance suite: `transcript` reads a session's items oldest first with their turns, tool calls paired with their… |
| [`turnControl.ts`](conformance/turnControl.ts.md)       | Conformance suite: `interrupt`, `send` while a turn runs, `steer` and `queue`. Busy turns come from… |
| [`turns.ts`](conformance/turns.ts.md)                   | Conformance suite: one turn runs end to end on a fresh session, and the session summary reads as the contract says. |
