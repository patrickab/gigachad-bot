# `src/conformance/contextInjection.ts`

Conformance suite: context blocks reach the prompt at a turn start and with a steer; user items show only sent text.

Consumes:
- scenarios revealPrompt and revealSteer

Provides:
- registerContextInjectionSuite(subject)

Invariants:
- Gated on contextInjection
- The steer test sends the steer right after send returns; the stored transcript must hold user items [startText, steerText] only, so a steer is a user item of the running turn
- The prompt must contain the block's label and text; live and stored user items hold only the sent text

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerContextInjectionSuite`](#interface-registerContextInjectionSuite) | function | ×1 | ×1 |  | `src/conformance/contextInjection.ts:26-88` |

<a id="interface-registerContextInjectionSuite"></a>

**`registerContextInjectionSuite`** · `src/conformance/contextInjection.ts:26-88` · function · ×1 files · ×1 uses

```ts
export function registerContextInjectionSuite(subject: ConformanceSubject): void
```
