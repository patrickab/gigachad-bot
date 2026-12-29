# `packages/harness-bridge/src/pi/properLockfile.d.ts`

Type declaration for the file locking library `proper-lockfile`, limited to what the MCP login file needs.

Consumes:
- The `proper-lockfile` package, which ships no types

Provides:
- Types for locking a file and releasing it, with stale takeover, retries and a compromised-lock callback

Facts:
- Another function or option of the library has to be declared here before it type-checks
- The default `onCompromised` throws from a timer

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×0 | ×0 |  | `packages/harness-bridge/src/pi/properLockfile.d.ts:14` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/properLockfile.d.ts:14` · unknown · ×0 files · ×0 uses
