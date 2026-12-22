# `src/conformance/toolServer.ts`

Conformance suite for the tool server kit end to end: role-granted MCP tools, refusal, wake and UI-only output.

Consumes:
- runRole and createToolServer from harness-bridge and harness-bridge/tools
- scenarios listServerTools and callServerTool
- the harness's capabilities (useHarnessCapabilities)

Provides:
- registerToolServerSuite(subject): registers nothing unless both tool scenarios exist

Invariants:
- Only the wake tests are gated, by the capability the server wakes through: the injected-context test with injectContext, the user-item test with steer and without injectContext
- A wake item is matched by its exact line (context_injected text, or user text equal to the line), since the scenario's own user message also contains the line
- A wake is awaited on the session's events until its item arrived and every turn has ended, then read from the transcript

Facts:
- The Pi and t3 rigs both declare injectContext, so the steer wake test runs on neither

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerToolServerSuite`](#interface-registerToolServerSuite) | function | ×1 | ×1 |  | `src/conformance/toolServer.ts:49-185` |

<a id="interface-registerToolServerSuite"></a>

**`registerToolServerSuite`** · `src/conformance/toolServer.ts:49-185` · function · ×1 files · ×1 uses

```ts
export function registerToolServerSuite(subject: ConformanceSubject): void
```
