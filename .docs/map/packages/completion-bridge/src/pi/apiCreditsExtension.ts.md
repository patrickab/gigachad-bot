# `packages/completion-bridge/src/pi/apiCreditsExtension.ts`

Pi extension that lets a model call refused for its usage limit go on over another account or a paid budget.
Entry: Pi extension that handles a model call refused for its limit

When a provider answers 429, the extension asks genai-host what to do: switch Claude account, use an API key's credits or Mistral's paid API budget. It applies that to the running Pi session and reports what calls on an API key cost. Without a gateway address and token in the environment it does nothing.

Consumes:
- genai-host at `PI_GATEWAY_URL` with `PI_GATEWAY_TOKEN`: `/relief` for the way around a limit, `/spend` for a call's cost
- Pi's private model runtime to set and remove an API key, as extensions have no public way to do it over a stored login

Provides:
- A refused API key is taken out and its error rewritten into a rate limit, which Pi retries
- The cost of each Anthropic call paid by an API key is reported before the repeat
- Keys are removed when their relief expires and at session shutdown, reloads included
- Failures to get relief or to record spend are logged, not thrown

Invariants:
- It is loaded after the extension that marks Mistral calls as Vibe calls, whose mark it removes for calls on the API budget
- The rewritten refusal never says "billing"

State:
- The reliefs in force per provider and the one paying for the current call, in memory of the extension instance

Facts:
- A relief without `until` is ended before the next call
- A 429 while already relieved asks for nothing: it is a short throttle that Pi's own retry waits out
- A Pi version without run-time API keys makes a key relief fail with a logged error
- The gateway timeout (35 s) is longer than genai-host waits for the backend
- The relief is remembered before the key is set, as Pi may set it and still throw

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/pi/relief.ts`](relief.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KEY_REFUSED_LIMIT`](#interface-KEY_REFUSED_LIMIT) | constant | ×0 | ×0 | Replaces a key's refusal, which Pi would not repeat, with a rate limit, which it does; never say "billing" here | `packages/completion-bridge/src/pi/apiCreditsExtension.ts:12` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/completion-bridge/src/pi/apiCreditsExtension.ts:37-105` |

<a id="interface-KEY_REFUSED_LIMIT"></a>

**`KEY_REFUSED_LIMIT`** · `packages/completion-bridge/src/pi/apiCreditsExtension.ts:12` · constant · ×0 files · ×0 uses

```ts
export const KEY_REFUSED_LIMIT
```

Replaces a key's refusal, which Pi would not repeat, with a rate limit, which it does; never say "billing" here

<a id="interface-default"></a>

**`default`** · `packages/completion-bridge/src/pi/apiCreditsExtension.ts:37-105` · function · ×0 files · ×0 uses

```ts
export default function (pi: ExtensionAPI): void
```
