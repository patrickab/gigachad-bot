# `packages/harness-bridge/src/conformance/stepHooks.ts`

Conformance tests for the hook that lets a consumer continue or stop an agent after each tool step.

Consumes:
- The subject's `toolCall` and `reply` scenarios; each turn is one step

Provides:
- Proof that a held step keeps its turn running, that stop completes the turn and that an interrupt ends a waiting step
- Proof that a step whose connection is gone waits until another connection attaches the hook

Facts:
- Tests return early on a harness without the `stepHooks` capability
- The suite does not check what a throwing hook does
- Two tests watch a held step for 1.5 s to show nothing happens, so shortening that wait weakens them

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerStepHookSuite`](#interface-registerStepHookSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/stepHooks.ts:46-221` |

<a id="interface-registerStepHookSuite"></a>

**`registerStepHookSuite`** · `packages/harness-bridge/src/conformance/stepHooks.ts:46-221` · function · ×1 files · ×1 uses

```ts
export function registerStepHookSuite(subject: ConformanceSubject): void
```
