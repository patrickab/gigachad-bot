# `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts`

Fingerprints the sources a Pi service runs, to tell a service from other sources apart.

Provides:
- A content hash over the `.ts` and `.json` files of this package's `src` and over the launch's extra modules

Invariants:
- Imports Node modules only: the service loads it before the sources it fingerprints

Facts:
- `.json` files count because the sources read data from them, such as the allow-list of environment variables
- A source file of another extension is not covered, so a change to it alone replaces no service
- Installed packages and files an extra module imports are not covered
- A checkout elsewhere with equal sources has the same fingerprint

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](../service/main.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readSourceFingerprint`](#interface-readSourceFingerprint) | function | ×2 | ×2 | Reads the sources anew at each call; throws when one cannot be read. | `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts:11-20` |

<a id="interface-readSourceFingerprint"></a>

**`readSourceFingerprint`** · `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts:11-20` · function · ×2 files · ×2 uses

```ts
export function readSourceFingerprint(extraModules: readonly string[] = []): string
```

Reads the sources anew at each call; throws when one cannot be read.
