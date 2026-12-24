# `packages/harness-bridge/src/conformance/commands.ts`

Conformance tests for listing and running a harness's own slash commands in a session.

Consumes:
- Two command names from the subject: one that starts a turn with an assistant message, one that runs without

Provides:
- Proof that an unknown command rejects `not_found` and a turn-starting command during a running turn rejects `conflict`
- Proof that a turnless command leaves the session idle

Invariants:
- A harness that declares `commands` must have `subject.commands` set, else the tests throw instead of skipping

Facts:
- A turnless command may answer null or a turn that completes: an engine cannot always tell beforehand
- The allowed command sources are listed by hand here, so a listed command with a source new to the contract fails the listing test until that source is added

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerCommandSuite`](#interface-registerCommandSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/commands.ts:16-103` |

<a id="interface-registerCommandSuite"></a>

**`registerCommandSuite`** · `packages/harness-bridge/src/conformance/commands.ts:16-103` · function · ×1 files · ×1 uses

```ts
export function registerCommandSuite(subject: ConformanceSubject): void
```
