# `packages/completion-bridge/src/pi/index.ts`

Adapter that serves completions, the model list and provider quotas through Pi's own runtime and logins.
Entry: Package entry `completion-bridge/pi`: creates the Pi bridge

It is the package's engine for completions, the model catalogue and quotas, and shares Pi's registry, logins and token refresh with the Pi sessions on the machine.

Consumes:
- Pi's model runtime, or a replacement passed in by tests
- The host's Claude accounts and API keys when passed in; without them a call refused by Anthropic for its limit is not repeated on a key

Provides:
- The full bridge: completions, model catalogue, model check, quota, reset redemption and going on after a used-up allowance
- The renewal of one of Pi's logins before Pi itself would

Invariants:
- Of the package's entries it is the one that loads the Pi SDK at run time; the API credits extension imports only its types
- Creating the bridge starts nothing: the runtime is loaded by the first call that needs it

Facts:
- Closing does nothing

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)
- [`packages/completion-bridge/src/pi/models.ts`](models.ts.md)
- [`packages/completion-bridge/src/pi/relief.ts`](relief.ts.md)
- [`packages/completion-bridge/src/pi/runtime.ts`](runtime.ts.md)
- [`packages/completion-bridge/src/pi/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createPiBridge`](#interface-createPiBridge) | function | ×0 | ×0 | Pi's runtime starts with the first call that needs it. Without `claudeCredits` no API key is used; the other options… | `packages/completion-bridge/src/pi/index.ts:12-29` |
| [`renewLogin`](runtime.ts.md#interface-renewLogin) | re-export | ×0 | ×0 | from packages/completion-bridge/src/pi/runtime.ts | `packages/completion-bridge/src/pi/index.ts:8` |

<a id="interface-createPiBridge"></a>

**`createPiBridge`** · `packages/completion-bridge/src/pi/index.ts:12-29` · function · ×0 files · ×0 uses

```ts
export function createPiBridge(
  options: { claudeCredits?: ClaudeCredits; models?: () => Promise<Models>; fetchJson?: FetchJson; postJson?: PostJson } = {},
): CompletionBridge
```

Pi's runtime starts with the first call that needs it. Without `claudeCredits` no API key is used; the other options are test seams.

<a id="interface-renewLogin"></a>

**`renewLogin`** · `packages/completion-bridge/src/pi/index.ts:8` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/pi/runtime.ts`](runtime.ts.md#interface-renewLogin)
