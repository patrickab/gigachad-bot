# `packages/harness-bridge/src/pi/service/usageMeters.ts`

Answers the question for subscription usage meters: plain Pi has none.

Provides:
- An empty list of meters for the plain Pi harness, not found for any other

Facts:
- The empty answer is deliberate: Pi 1.11 exposes no subscription usage
- No credential is read and no provider is called

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/definition.ts`](../definition.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`USAGE_METER_METHODS`](#interface-USAGE_METER_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/usageMeters.ts:12-14` |
| [`UsageInput`](#interface-UsageInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/usageMeters.ts:16` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/usageMeters.ts:31` |

<a id="interface-USAGE_METER_METHODS"></a>

**`USAGE_METER_METHODS`** · `packages/harness-bridge/src/pi/service/usageMeters.ts:12-14` · constant · ×1 files · ×1 uses

```ts
export const USAGE_METER_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-UsageInput"></a>

**`UsageInput`** · `packages/harness-bridge/src/pi/service/usageMeters.ts:16` · type · ×1 files · ×1 uses

```ts
export type UsageInput
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/usageMeters.ts:31` · unknown · ×1 files · ×1 uses
