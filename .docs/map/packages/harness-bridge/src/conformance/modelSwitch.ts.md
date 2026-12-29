# `packages/harness-bridge/src/conformance/modelSwitch.ts`

Conformance tests for changing a session's model and thinking level, also while a turn runs.

Consumes:
- The harness's model list from the engine, which must hold the subject's model and at least one other
- Thinking levels on both the subject's model and the second one

Provides:
- Proof that a switch is answered, stored and announced on the session's stream
- Proof that a switch during a running turn is accepted, keeps the transcript and is still the session's model after the next turn completed; which model answered is not checked
- Proof that an empty change, an unlisted model or an unlisted thinking level rejects `invalid_input` and changes nothing

Invariants:
- A subject that declares `modelSwitch` with only one listed model fails: the suite throws
- A tested model that lists no thinking level other than the session's current one fails the suite: it throws

Facts:
- The unlisted-level refusal is checked only when the subject's model leaves some level unlisted

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerModelSwitchSuite`](#interface-registerModelSwitchSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/modelSwitch.ts:19-120` |

<a id="interface-registerModelSwitchSuite"></a>

**`registerModelSwitchSuite`** · `packages/harness-bridge/src/conformance/modelSwitch.ts:19-120` · function · ×1 files · ×1 uses

```ts
export function registerModelSwitchSuite(subject: ConformanceSubject): void
```
