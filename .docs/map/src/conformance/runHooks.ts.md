# `src/conformance/runHooks.ts`

Conformance suite for run hooks: onRunEnd, onUsage, attachHooks and beforeTool path guarding.

Consumes:
- scenarios reply, fail, slowReply, busy, reportUsage, writeFile, readFile
- subject.toolHookLimits, subject.toolNames.read and write
- a second and a closed creator connection (subject.connect)

Provides:
- registerRunHookSuite(subject)

Invariants:
- onRunEnd, continue, stop, onUsage and attachHooks tests run on every subject, not gated by toolHooks; onUsage asserts context.usedTokens > 0 only with capability contextUsage
- stop test (queue gated) expects the dropped queued turn to await as interrupted
- beforeTool tests are gated on toolHooks; a denial's tool_result output must contain the one-line reason; a throwing decide must deny (file not written, tool_result isError), its text is not asserted
- The approval test asserts no dialog events, no pending dialogs and no native item whose data mentions the gated call's callId
- A call made with no registered decide must wait (status running, file not written) until attachHooks on a new connection

Facts:
- t3's failure text 'beforeTool hook failed' and its approval native items are tested in test/t3/forkBehaviour.test.ts

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerRunHookSuite`](#interface-registerRunHookSuite) | function | ×1 | ×1 |  | `src/conformance/runHooks.ts:125-535` |

<a id="interface-registerRunHookSuite"></a>

**`registerRunHookSuite`** · `src/conformance/runHooks.ts:125-535` · function · ×1 files · ×1 uses

```ts
export function registerRunHookSuite(subject: ConformanceSubject): void
```
