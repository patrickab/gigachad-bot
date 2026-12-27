# `packages/completion-bridge/src/pi/relief.ts`

What a call does whose allowance is used up: another Claude account, an API key's credits, or Mistral's API budget.

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/completion-bridge/src/pi/apiCreditsExtension.ts`](apiCreditsExtension.ts.md)
- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)
- [`packages/completion-bridge/src/pi/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isKeyRefused`](#interface-isKeyRefused) | function | ×2 | ×3 | Whether Anthropic refused the API key of a call: no credit left, or the key is wrong, revoked or not permitted. | `packages/completion-bridge/src/pi/relief.ts:22-24` |
| [`ReliefDesk`](#interface-ReliefDesk) | type | ×1 | ×2 |  | `packages/completion-bridge/src/pi/relief.ts:10-14` |
| [`createRelief`](#interface-createRelief) | function | ×1 | ×1 |  | `packages/completion-bridge/src/pi/relief.ts:26-48` |
| [`isCreditGone`](#interface-isCreditGone) | function | ×0 | ×0 | Whether Anthropic refused an API key because its credits are gone or a spend limit set in the Console is reached. | `packages/completion-bridge/src/pi/relief.ts:17-19` |

<a id="interface-isKeyRefused"></a>

**`isKeyRefused`** · `packages/completion-bridge/src/pi/relief.ts:22-24` · function · ×2 files · ×3 uses

```ts
export function isKeyRefused(errorMessage: string | undefined): boolean
```

Whether Anthropic refused the API key of a call: no credit left, or the key is wrong, revoked or not permitted.

<a id="interface-ReliefDesk"></a>

**`ReliefDesk`** · `packages/completion-bridge/src/pi/relief.ts:10-14` · type · ×1 files · ×2 uses

```ts
export type ReliefDesk
```

<a id="interface-createRelief"></a>

**`createRelief`** · `packages/completion-bridge/src/pi/relief.ts:26-48` · function · ×1 files · ×1 uses

```ts
export function createRelief(readMistral: () => Promise<UsageReport | undefined>, claudeCredits?: ClaudeCredits): ReliefDesk
```

<a id="interface-isCreditGone"></a>

**`isCreditGone`** · `packages/completion-bridge/src/pi/relief.ts:17-19` · function · ×0 files · ×0 uses

```ts
export function isCreditGone(errorMessage: string | undefined): boolean
```

Whether Anthropic refused an API key because its credits are gone or a spend limit set in the Console is reached.
