# `packages/completion-bridge/src/pi/index.ts`

Adapter that serves completions, the model list and provider quotas through Pi's own runtime and logins.
Entry: Package entry `completion-bridge/pi`: creates the Pi bridge

It is the always-available engine of the package: it runs every completion that does not go to OMP, and it alone answers which models exist and how much quota is left. It shares Pi's registry, logins and token refresh with the Pi sessions on the machine.

Consumes:
- Pi's model runtime, or a replacement passed in by tests

Provides:
- The full bridge: completions, model catalogue, model check and quota

Invariants:
- This is the only package entry that imports the Pi SDK
- Creating the bridge starts nothing: the runtime is loaded by the first call that needs it

Facts:
- Both options are test seams (a fake provider, a fake quota endpoint)
- Closing does nothing, because the runtime lives in the same process

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/completion-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/completion-bridge/src/pi/completions.ts`](completions.ts.md)
- [`packages/completion-bridge/src/pi/login.ts`](login.ts.md)
- [`packages/completion-bridge/src/pi/models.ts`](models.ts.md)
- [`packages/completion-bridge/src/pi/runtime.ts`](runtime.ts.md)
- [`packages/completion-bridge/src/pi/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaudeLoginRefused`](login.ts.md#interface-ClaudeLoginRefused) | re-export | ×0 | ×0 | from packages/completion-bridge/src/pi/login.ts | `packages/completion-bridge/src/pi/index.ts:11` |
| [`createPiBridge`](#interface-createPiBridge) | function | ×0 | ×0 | The bridge over Pi's runtime; both options are test seams (pi-ai's faux provider, a fake quota endpoint). | `packages/completion-bridge/src/pi/index.ts:16-26` |
| [`finishClaudeLogin`](login.ts.md#interface-finishClaudeLogin) | re-export | ×0 | ×0 | from packages/completion-bridge/src/pi/login.ts | `packages/completion-bridge/src/pi/index.ts:11` |
| [`renewLogin`](runtime.ts.md#interface-renewLogin) | re-export | ×0 | ×0 | from packages/completion-bridge/src/pi/runtime.ts | `packages/completion-bridge/src/pi/index.ts:12` |
| [`startClaudeLogin`](login.ts.md#interface-startClaudeLogin) | re-export | ×0 | ×0 | from packages/completion-bridge/src/pi/login.ts | `packages/completion-bridge/src/pi/index.ts:11` |

<a id="interface-ClaudeLoginRefused"></a>

**`ClaudeLoginRefused`** · `packages/completion-bridge/src/pi/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/pi/login.ts`](login.ts.md#interface-ClaudeLoginRefused)

<a id="interface-createPiBridge"></a>

**`createPiBridge`** · `packages/completion-bridge/src/pi/index.ts:16-26` · function · ×0 files · ×0 uses

```ts
export function createPiBridge(options: { models?: () => Promise<Models>; fetchJson?: FetchJson } = {}): CompletionBridge
```

The bridge over Pi's runtime; both options are test seams (pi-ai's faux provider, a fake quota endpoint).

<a id="interface-finishClaudeLogin"></a>

**`finishClaudeLogin`** · `packages/completion-bridge/src/pi/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/pi/login.ts`](login.ts.md#interface-finishClaudeLogin)

<a id="interface-renewLogin"></a>

**`renewLogin`** · `packages/completion-bridge/src/pi/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/pi/runtime.ts`](runtime.ts.md#interface-renewLogin)

<a id="interface-startClaudeLogin"></a>

**`startClaudeLogin`** · `packages/completion-bridge/src/pi/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/completion-bridge/src/pi/login.ts`](login.ts.md#interface-startClaudeLogin)
