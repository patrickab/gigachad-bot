# `packages/completion-bridge/src/pi/apiCreditsExtension.ts`

Pi extension of gigachad's agents (chat threads and factory agents): a call refused for its limit goes on, on another…

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/pi/relief.ts`](relief.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KEY_REFUSED_LIMIT`](#interface-KEY_REFUSED_LIMIT) | constant | ×0 | ×0 | Stands in for Anthropic's refusal of a key, which neither Pi nor the factory repeats: as a rate limit the call goes on… | `packages/completion-bridge/src/pi/apiCreditsExtension.ts:21` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/completion-bridge/src/pi/apiCreditsExtension.ts:46-115` |

<a id="interface-KEY_REFUSED_LIMIT"></a>

**`KEY_REFUSED_LIMIT`** · `packages/completion-bridge/src/pi/apiCreditsExtension.ts:21` · constant · ×0 files · ×0 uses

```ts
export const KEY_REFUSED_LIMIT
```

Stands in for Anthropic's refusal of a key, which neither Pi nor the factory repeats: as a rate limit the
call goes on with the next key or waits for the subscription. Without "billing", which Pi never repeats.

<a id="interface-default"></a>

**`default`** · `packages/completion-bridge/src/pi/apiCreditsExtension.ts:46-115` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI): void
```
