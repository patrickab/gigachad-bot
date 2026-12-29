# `packages/harness-bridge/src/conformance/runHooks.ts`

Conformance tests for the callbacks on a run's end and before tool calls.

Run hooks let a consumer continue or stop an agent after a run, and allow or deny its tool calls. The suite checks them on sessions created with hooks and on hooks attached later from another connection, with a guard on file paths as the example.

Consumes:
- The conformance subject: its scenarios, workspaces and tool names, a second connection, and a `readFile` scenario with a named read tool where the harness declares `toolHooks`

Provides:
- Proof that `onRunEnd` is called once per run end, that `continue` and `stop` take effect, and that a throwing one counts as done
- Proof that a gated call without a registered `decide` waits and is decided after a later attach
- Proof that `beforeTool` sees a file-writing call whole, with absolute paths of what it writes, and that the call's approval shows as no dialog or `native` item
- The recording helpers for hook calls, exported for other tests

Invariants:
- Whether tool calls are gated is fixed when a session is created: attaching `beforeTool` to an ungated session, or hooks without it to a gated one, rejects `invalid_input`

Facts:
- The suite does not check `afterStep`, nor what a throwing `decide` does
- The tool-hook tests return early without the capability `toolHooks`, the queued-message one without `queue`
- The waiting-call test proves that nothing happens by watching a fixed time, so shortening that weakens it
- A read-only tool reaches `decide` only when `alsoTools` names it
- A denial reason spanning lines arrives in the tool result as one line

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerRunHookSuite`](#interface-registerRunHookSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/runHooks.ts:100-355` |
| [`Recording`](#interface-Recording) | class | ×0 | ×0 | Entries recorded by a hook, awaited by count or by kind. | `packages/harness-bridge/src/conformance/runHooks.ts:46-63` |
| [`recordingRunEnds`](#interface-recordingRunEnds) | function | ×0 | ×0 | Records every run end and answers the `index`th with `decisions[index]`, later ones `done`. | `packages/harness-bridge/src/conformance/runHooks.ts:66-74` |

<a id="interface-registerRunHookSuite"></a>

**`registerRunHookSuite`** · `packages/harness-bridge/src/conformance/runHooks.ts:100-355` · function · ×1 files · ×1 uses

```ts
export function registerRunHookSuite(subject: ConformanceSubject): void
```

<a id="interface-Recording"></a>

**`Recording`** · `packages/harness-bridge/src/conformance/runHooks.ts:46-63` · class · ×0 files · ×0 uses

```ts
export class Recording<Entry>
```

Entries recorded by a hook, awaited by count or by kind.

<a id="interface-recordingRunEnds"></a>

**`recordingRunEnds`** · `packages/harness-bridge/src/conformance/runHooks.ts:66-74` · function · ×0 files · ×0 uses

```ts
export function recordingRunEnds(decisions: RunEndDecision[] = []): { runEnds: Recording<RunEnd>; onRunEnd: RunHooks["onRunEnd"] }
```

Records every run end and answers the `index`th with `decisions[index]`, later ones `done`.
