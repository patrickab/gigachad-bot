# `packages/completion-bridge/src/pi/relief.ts`

Decides how a model call goes on once its allowance is used up, and recognises refused Anthropic API keys.

Anthropic cases are handed to the Claude credits service the caller passes in. Mistral moves to its paid API budget only when its usage report shows the plan used up and budget left.

Consumes:
- A reader of Mistral's usage report, whose limit windows include `api` for the paid budget
- The Claude credits contract (another account or API key), if the caller has one

Provides:
- A desk that offers relief, says whether credit is left and records spend; providers other than Mistral and Anthropic get none
- A Mistral relief lasts two minutes, after which the plan's allowance is tried again
- Tests on Anthropic's error text for gone credits or spend limit, and for a refused key (those, or 401/403)

Facts:
- Mistral also answers 429 to too many calls at once, so a 429 alone does not move to paid calls
- The refusal checks match error message wording, so a changed wording goes unrecognised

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
| [`isKeyRefused`](#interface-isKeyRefused) | function | ×2 | ×3 | Whether Anthropic refused a call's API key: no credit left, or the key is wrong, revoked or not permitted. | `packages/completion-bridge/src/pi/relief.ts:20-22` |
| [`ReliefDesk`](#interface-ReliefDesk) | type | ×1 | ×2 |  | `packages/completion-bridge/src/pi/relief.ts:8-12` |
| [`createRelief`](#interface-createRelief) | function | ×1 | ×1 |  | `packages/completion-bridge/src/pi/relief.ts:24-46` |
| [`isCreditGone`](#interface-isCreditGone) | function | ×0 | ×0 | Whether Anthropic refused an API key for gone credits or a reached spend limit. | `packages/completion-bridge/src/pi/relief.ts:15-17` |

<a id="interface-isKeyRefused"></a>

**`isKeyRefused`** · `packages/completion-bridge/src/pi/relief.ts:20-22` · function · ×2 files · ×3 uses

```ts
export function isKeyRefused(errorMessage: string | undefined): boolean
```

Whether Anthropic refused a call's API key: no credit left, or the key is wrong, revoked or not permitted.

<a id="interface-ReliefDesk"></a>

**`ReliefDesk`** · `packages/completion-bridge/src/pi/relief.ts:8-12` · type · ×1 files · ×2 uses

```ts
export type ReliefDesk
```

<a id="interface-createRelief"></a>

**`createRelief`** · `packages/completion-bridge/src/pi/relief.ts:24-46` · function · ×1 files · ×1 uses

```ts
export function createRelief(readMistral: () => Promise<UsageReport | undefined>, claudeCredits?: ClaudeCredits): ReliefDesk
```

<a id="interface-isCreditGone"></a>

**`isCreditGone`** · `packages/completion-bridge/src/pi/relief.ts:15-17` · function · ×0 files · ×0 uses

```ts
export function isCreditGone(errorMessage: string | undefined): boolean
```

Whether Anthropic refused an API key for gone credits or a reached spend limit.
