# `packages/harness-bridge/src/conformance/notices.ts`

Conformance tests that a warning, error or info notice from a harness shows as a notice in the transcript.

Consumes:
- The subject's optional `notify` scenario

Provides:
- Proof that a notice is stored once with its level and text, and equals its last live version
- Proof that the notice does not also show as a raw `native` item

Facts:
- The scenario's presence alone gates the suite: a subject without `notify` passes silently, even when its harness declares `statusItems`

## Directory

- [`packages/harness-bridge/src/conformance/`](../conformance.md)

## Imports

- [`packages/harness-bridge/src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`packages/harness-bridge/src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerNoticeSuite`](#interface-registerNoticeSuite) | function | ×1 | ×1 |  | `packages/harness-bridge/src/conformance/notices.ts:14-68` |

<a id="interface-registerNoticeSuite"></a>

**`registerNoticeSuite`** · `packages/harness-bridge/src/conformance/notices.ts:14-68` · function · ×1 files · ×1 uses

```ts
export function registerNoticeSuite(subject: ConformanceSubject): void
```
