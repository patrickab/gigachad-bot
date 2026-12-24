# `packages/harness-bridge/src/conformance/toolServer.ts`

Conformance tests that tools served by harness-bridge work end to end from inside an agent session.

The tool server kit offers a consumer's own tools to agents, limited per role. The suite starts a session from a role that may use one of two tools and checks listing, calling, refusal, waking the session and output meant only for the UI.

Consumes:
- The subject's `listServerTools` and `callServerTool` scenarios
- Role running and the tool server kit, beyond the engine contract the other suites keep to

Provides:
- Proof that a role sees and can run only the tools it names; a withheld tool is refused without running
- Proof that a tool learns the calling session and role
- Proof that UI-only output reaches its callback and never the transcript or events

State:
- One tool server for the suite, with every received call and UI-only part recorded in memory

Facts:
- Without both scenarios no test is registered at all, so the suite is missing from the output instead of shown as passed
- A wake from a tool becomes injected context where the harness supports it, else a steered user message
- Tool-call names are never asserted: they differ per harness
- This is the one suite that loads the MCP SDK

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerToolServerSuite`](#interface-registerToolServerSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/toolServer.ts:49-185` |

<a id="interface-registerToolServerSuite"></a>

**`registerToolServerSuite`** · `packages/harness-bridge/src/conformance/toolServer.ts:49-185` · function · ×1 files · ×1 uses

```ts
export function registerToolServerSuite(subject: ConformanceSubject): void
```
