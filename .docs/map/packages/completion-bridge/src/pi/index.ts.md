# `packages/completion-bridge/src/pi/index.ts`

completion-bridge/pi: completions, the model list and the quota over Pi's own runtime and logins.

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)
- [`packages/completion-bridge/src/pi/models.ts`](models.ts.md)
- [`packages/completion-bridge/src/pi/runtime.ts`](runtime.ts.md)
- [`packages/completion-bridge/src/pi/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createPiBridge`](#interface-createPiBridge) | function | ×0 | ×0 | The bridge over Pi's runtime; both options are test seams (pi-ai's faux provider, a fake quota endpoint). | `packages/completion-bridge/src/pi/index.ts:12-22` |

<a id="interface-createPiBridge"></a>

**`createPiBridge`** · `packages/completion-bridge/src/pi/index.ts:12-22` · function · ×0 files · ×0 uses

```ts
export function createPiBridge(options: { models?: () => Promise<Models>; fetchJson?: FetchJson } = {}): CompletionBridge
```

The bridge over Pi's runtime; both options are test seams (pi-ai's faux provider, a fake quota endpoint).
