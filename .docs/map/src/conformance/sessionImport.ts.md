# `src/conformance/sessionImport.ts`

Conformance suite for importNative: idle session on a copy, turns continue on it, given file unchanged.

Consumes:
- ConformanceSubject.nativeSession (write, continuedFile)
- scenarios loadedDefinition and reply
- definitions.ts writeMarkedDefinition and expectLoadedDefinition
- a second subject.connect() connection

Provides:
- registerSessionImportSuite(subject)

Invariants:
- Tests return early unless the subject's harness declares importSessions
- The continued file must be a different path from the given file, start with its bytes from before the turn and grow after a turn (append-only native file)
- Re-importing the same path, also over another connection by a `/./` path form, answers the same session id and workspace list holds exactly that one session
- A file with no native session header rejects invalid_input; a file whose workspace was removed either imports or rejects invalid_input (the message is not asserted; t3's naming of the workspace is in test/t3/forkBehaviour.test.ts)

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
