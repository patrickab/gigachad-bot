# `src/conformance/toolServer.ts`

Conformance suite for the tool server kit end to end: role-granted MCP tools, refusal, wake and UI-only output.

Consumes:
- runRole and createToolServer from harness-bridge and harness-bridge/tools
- scenarios listServerTools and callServerTool
- the harness's capabilities (useHarnessCapabilities)

Provides:
- registerToolServerSuite(subject): registers nothing unless both tool scenarios exist

Invariants:
- Only the wake test is gated: it runs only with capability steer, since the tool server wakes a session by a steer send
- A wake is read from the transcript as a user item and from events until the turns it started ended

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerToolServerSuite`](#interface-registerToolServerSuite) | function | ×1 | ×1 |  | `src/conformance/toolServer.ts:41-156` |

<a id="interface-registerToolServerSuite"></a>

**`registerToolServerSuite`** · `src/conformance/toolServer.ts:41-156` · function · ×1 files · ×1 uses

```ts
export function registerToolServerSuite(subject: ConformanceSubject): void
```
