# `src/pi/service/usageMeters.ts`

Operation group of usage meters: pi-bare has none, so it answers an empty list.

Declares capability `usage`; any harness other than pi-bare is not_found. No credential is read.

Consumes:
- PI_BARE_HARNESS

Provides:
- pi.usage service method

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/definition.ts`](../definition.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`USAGE_METER_METHODS`](#interface-USAGE_METER_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `src/pi/service/usageMeters.ts:12-14` |
| [`UsageInput`](#interface-UsageInput) | type | ×1 | ×1 |  | `src/pi/service/usageMeters.ts:16` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/usageMeters.ts:31` |

<a id="interface-USAGE_METER_METHODS"></a>

**`USAGE_METER_METHODS`** · `src/pi/service/usageMeters.ts:12-14` · constant · ×1 files · ×1 uses

```ts
export const USAGE_METER_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-UsageInput"></a>

**`UsageInput`** · `src/pi/service/usageMeters.ts:16` · type · ×1 files · ×1 uses

```ts
export type UsageInput
```

<a id="interface-default"></a>

**`default`** · `src/pi/service/usageMeters.ts:31` · unknown · ×1 files · ×1 uses
