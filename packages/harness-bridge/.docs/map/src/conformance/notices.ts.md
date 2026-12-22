# `src/conformance/notices.ts`

Conformance suite: a harness notice is a notice item, live and stored, never a native item.

Consumes:
- scenario notify (optional)

Provides:
- registerNoticeSuite(subject)

Invariants:
- Gated on the scenario notify existing, not on the statusItems capability
- Asserts no native item whose data holds the notice text, live or stored; the fork's system_notice kind is checked in test/t3/forkBehaviour.test.ts

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerNoticeSuite`](#interface-registerNoticeSuite) | function | ×1 | ×1 |  | `src/conformance/notices.ts:14-62` |

<a id="interface-registerNoticeSuite"></a>

**`registerNoticeSuite`** · `src/conformance/notices.ts:14-62` · function · ×1 files · ×1 uses

```ts
export function registerNoticeSuite(subject: ConformanceSubject): void
```
