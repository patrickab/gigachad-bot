# `pi-host/src/host/local/sandbox.ts`

The `sandboxed` spawn strategy (C4, C5): Pi in an Agents-in-a-box container through `agent-sandbox pi-rpc`, with the…

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/auth.ts`](../../auth.ts.md)
- [`pi-host/src/host/index.ts`](../index.ts.md)
- [`pi-host/src/host/local/env.ts`](env.ts.md)
- [`pi-host/src/host/local/paths.ts`](paths.ts.md)

## Imported by

- [`pi-host/src/host/local/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`spawnSandboxed`](#interface-spawnSandboxed) | function | ×1 | ×1 | Start a sandboxed child; its session directory exists first, so the bind mount never creates it. | `pi-host/src/host/local/sandbox.ts:55-65` |
| [`SandboxOptions`](#interface-SandboxOptions) | type | ×0 | ×0 |  | `pi-host/src/host/local/sandbox.ts:18-23` |

<a id="interface-spawnSandboxed"></a>

**`spawnSandboxed`** · `pi-host/src/host/local/sandbox.ts:55-65` · function · ×1 files · ×1 uses

```ts
export async function spawnSandboxed(options: SandboxOptions, cwd: string, piArgs: string[]): Promise<PiChild>
```

Start a sandboxed child; its session directory exists first, so the bind mount never creates it.

<a id="interface-SandboxOptions"></a>

**`SandboxOptions`** · `pi-host/src/host/local/sandbox.ts:18-23` · type · ×0 files · ×0 uses

```ts
export type SandboxOptions
```
