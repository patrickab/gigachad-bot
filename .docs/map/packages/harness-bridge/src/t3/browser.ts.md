# `packages/harness-bridge/src/t3/browser.ts`

The stream of a t3 session's browser (`browser`, capability `browser`): the fork's preview stream WebSocket.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/browser.ts:18` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/browser.ts:19` |
| [`browser`](#interface-browser) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/browser.ts:27-46` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/browser.ts:18` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/browser.ts:19` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-browser"></a>

**`browser`** · `packages/harness-bridge/src/t3/browser.ts:27-46` · function · ×0 files · ×0 uses

```ts
export async function browser(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
): Promise<{ streamUrl: string }>
```
