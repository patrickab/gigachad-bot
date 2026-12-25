# `packages/harness-bridge/src/pi/service/sourceFingerprint.ts`

Computes a fingerprint of the Pi service's source files, by which a service running old code is recognised.

A code change inside the service shows in neither its protocol version nor its method list. The service takes this fingerprint when it starts and reports it; a client that asks for it compares it with its own process's, and that with the sources on disk.

Consumes:
- The TypeScript files of harness-bridge's `src` and the launch's extra modules, read from disk at each call

Provides:
- The same value for the same content, also in another checkout

Invariants:
- It imports Node modules only, so the service can compute it before loading the sources it covers

Facts:
- Installed packages and files an extra module imports are not covered: a change there alone replaces no service
- Any change in `src` counts, also in parts the service does not run, such as the conformance suite

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](main.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readSourceFingerprint`](#interface-readSourceFingerprint) | function | ×2 | ×2 | Reads the sources anew at each call; throws when one cannot be read. | `packages/harness-bridge/src/pi/service/sourceFingerprint.ts:15-24` |

<a id="interface-readSourceFingerprint"></a>

**`readSourceFingerprint`** · `packages/harness-bridge/src/pi/service/sourceFingerprint.ts:15-24` · function · ×2 files · ×2 uses

```ts
export function readSourceFingerprint(extraModules: readonly string[] = []): string
```

Reads the sources anew at each call; throws when one cannot be read.
