# `packages/machine-settings/src/browser-scope.ts`

Defines the systemd slice and CPU limit under which agents' browsers run, shared by genai-host and the agent factory.

Provides:
- The slice name, the CPU quota of one browser and the `systemd-run` options that apply both

Invariants:
- It must stay free of imports: a factory task's runner loads it through packages/agent-factory/src/base/spawn.ts

Facts:
- Without `--expand-environment=no` systemd-run rewrites `${NAME}` and `$$` in text typed into a page

## Directory

- [`packages/machine-settings/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_CPU_QUOTA_PERCENT`](#interface-BROWSER_CPU_QUOTA_PERCENT) | constant | ×0 | ×0 | Of one browser. | `packages/machine-settings/src/browser-scope.ts:5` |
| [`BROWSER_SCOPE_OPTIONS`](#interface-BROWSER_SCOPE_OPTIONS) | constant | ×0 | ×0 | The options of `systemd-run --user --scope` for a command that may start a browser. | `packages/machine-settings/src/browser-scope.ts:7-12` |
| [`BROWSER_SLICE`](#interface-BROWSER_SLICE) | constant | ×0 | ×0 |  | `packages/machine-settings/src/browser-scope.ts:3` |

<a id="interface-BROWSER_CPU_QUOTA_PERCENT"></a>

**`BROWSER_CPU_QUOTA_PERCENT`** · `packages/machine-settings/src/browser-scope.ts:5` · constant · ×0 files · ×0 uses

```ts
export const BROWSER_CPU_QUOTA_PERCENT
```

Of one browser.

<a id="interface-BROWSER_SCOPE_OPTIONS"></a>

**`BROWSER_SCOPE_OPTIONS`** · `packages/machine-settings/src/browser-scope.ts:7-12` · constant · ×0 files · ×0 uses

```ts
export const BROWSER_SCOPE_OPTIONS: readonly string[]
```

The options of `systemd-run --user --scope` for a command that may start a browser.

<a id="interface-BROWSER_SLICE"></a>

**`BROWSER_SLICE`** · `packages/machine-settings/src/browser-scope.ts:3` · constant · ×0 files · ×0 uses

```ts
export const BROWSER_SLICE
```
