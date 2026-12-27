# `packages/agent-factory/src/pi/cli-test-kit.ts`

Test helper that speeds up tests of the Pi extension by reading its tool descriptions once per test file

The extension asks the factory's command line for the `factory` tool's description in a child process each time it offers that tool, and each child loads the whole factory. With this helper the first read per command runs that child and later ones get the same answer.

Consumes:
- The extension reading its descriptions through `Bun.spawnSync` with the command line's path as second word

Provides:
- Kept answers for the length of one test file; other synchronous child processes run as usual

Invariants:
- Called once at the top of a test file: it replaces `Bun.spawnSync` before the tests and restores it after them

State:
- In memory: one kept child result per command

Facts:
- Only the command and, for `--tool-spec`, the agent role tell reads apart: a test that varies another environment variable gets the first answer again

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useKeptCliSpecs`](#interface-useKeptCliSpecs) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/cli-test-kit.ts:14-32` |

<a id="interface-useKeptCliSpecs"></a>

**`useKeptCliSpecs`** · `packages/agent-factory/src/pi/cli-test-kit.ts:14-32` · function · ×0 files · ×0 uses

```ts
export function useKeptCliSpecs(): void
```
