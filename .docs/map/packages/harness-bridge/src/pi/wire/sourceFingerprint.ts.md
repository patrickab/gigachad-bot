# `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts`

The fingerprint of the sources a Pi service runs: `service/main.ts` takes it at the service's start, `client.ts`…

## Directory

- [`packages/harness-bridge/src/pi/wire/`](../wire.md)

## Imported by

- [`packages/harness-bridge/src/pi/client.ts`](../client.ts.md)
- [`packages/harness-bridge/src/pi/service/main.ts`](../service/main.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readSourceFingerprint`](#interface-readSourceFingerprint) | function | ×2 | ×2 | Reads the sources anew at each call; throws when one cannot be read. | `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts:15-24` |

<a id="interface-readSourceFingerprint"></a>

**`readSourceFingerprint`** · `packages/harness-bridge/src/pi/wire/sourceFingerprint.ts:15-24` · function · ×2 files · ×2 uses

```ts
export function readSourceFingerprint(extraModules: readonly string[] = []): string
```

Reads the sources anew at each call; throws when one cannot be read.
