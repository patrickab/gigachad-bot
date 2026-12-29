# `packages/harness-bridge/src/conformance/injectedContext.ts`

Conformance tests for adding context to a session's agent that is not a user message.

Background processes, tool servers or other consumers can hand an agent information while it works or rests. The suite covers an injection into a running turn, one that starts a turn, and one kept for later on an idle session.

Consumes:
- The capabilities `injectContext` and `idleContext`
- The subject's reveal scenarios where present, which show what the agent received; without them only the answer, item and events are checked

Provides:
- Proof that an injection is stored and announced exactly once as its own item, never as a user message or pending message
- Proof that an injection into an idle session that should not start a turn adds its item and reaches the agent at its next turn, on a harness with `idleContext`
- Proof that an injection overtaken by an interrupt starts no turn and reaches the agent once with the next turn
- Proof that repeated and concurrent calls with one key add one item, and that such a call into a running turn answers only once the transcript holds it

Invariants:
- Empty text, an empty summary, an empty key or a summary with a line break rejects `invalid_input` before anything is added

Facts:
- Without `idleContext`, the suite does not check how an idle injection that should start no turn is refused
- An engine may announce the item only once the agent read it, so with a `busy` turn the test interrupts before waiting for the item
- The overtaken-by-interrupt case is checked only with `idleContext`: keeping context without a turn is that capability
- The idle item belongs to a turn id that never starts
- That a keyed call stays open while the agent reads nothing is checked only with `idleContext`, since the case ends by an interrupt

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerInjectedContextSuite`](#interface-registerInjectedContextSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/injectedContext.ts:36-321` |

<a id="interface-registerInjectedContextSuite"></a>

**`registerInjectedContextSuite`** · `packages/harness-bridge/src/conformance/injectedContext.ts:36-321` · function · ×1 files · ×1 uses

```ts
export function registerInjectedContextSuite(subject: ConformanceSubject): void
```
