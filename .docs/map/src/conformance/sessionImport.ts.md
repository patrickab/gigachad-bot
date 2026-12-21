# `src/conformance/sessionImport.ts`

Conformance suite for importNative: idle session on a copy, turns continue on it, given file unchanged.

Runs only when the subject harness declares importSessions; native files come from the subject's nativeSession.write and continuedFile.

Consumes:
- ConformanceSubject.nativeSession (write, continuedFile)
- definitions.ts helpers

Provides:
- registerSessionImportSuite(subject)

## Directory

- [`src/conformance/`](../conformance.md)

## Imports

- [`src/conformance/definitions.ts`](definitions.ts.md)
- [`src/conformance/subject.ts`](subject.ts.md)

## Imported by

- [`src/conformance/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerSessionImportSuite`](#interface-registerSessionImportSuite) | function | ×1 | ×1 |  | `src/conformance/sessionImport.ts:20-175` |

<a id="interface-registerSessionImportSuite"></a>

**`registerSessionImportSuite`** · `src/conformance/sessionImport.ts:20-175` · function · ×1 files · ×1 uses

```ts
export function registerSessionImportSuite(subject: ConformanceSubject): void
```
