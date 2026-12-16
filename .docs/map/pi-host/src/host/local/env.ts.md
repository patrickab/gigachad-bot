# `pi-host/src/host/local/env.ts`

The environment a local Pi child or the `agent-sandbox` CLI of a sandboxed one inherits (M6): an allowlist over…

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imported by

- [`pi-host/src/host/local/index.ts`](index.ts.md)
- [`pi-host/src/host/local/sandbox.ts`](sandbox.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`USER_SESSION_ENV`](#interface-USER_SESSION_ENV) | constant | ×1 | ×1 | Marks a Pi child as a session a person drives through pi-host, unlike the Pi processes agents start (factory coders,… | `pi-host/src/host/local/env.ts:57` |
| [`childEnv`](#interface-childEnv) | function | ×1 | ×2 | The allowlisted environment a Pi child gets. Pi's own update check is off, the version is pinned. | `pi-host/src/host/local/env.ts:41-50` |
| [`gatewayEnv`](#interface-gatewayEnv) | function | ×1 | ×1 | What a local child's `gateway-provider` extension reads: this pi-host's `/v1` and the gateway-only token (C1, D17). | `pi-host/src/host/local/env.ts:60-62` |
| [`sandboxEnv`](#interface-sandboxEnv) | function | ×1 | ×1 | The environment of a sandboxed child's `agent-sandbox` process: the C4 basics plus the gateway-only token (C1). | `pi-host/src/host/local/env.ts:68-76` |

<a id="interface-USER_SESSION_ENV"></a>

**`USER_SESSION_ENV`** · `pi-host/src/host/local/env.ts:57` · constant · ×1 files · ×1 uses

```ts
export const USER_SESSION_ENV
```

Marks a Pi child as a session a person drives through pi-host, unlike the Pi processes agents start (factory
coders, subagents). The user's `session-titles` Pi extension names only such sessions and drops the variable from
its own process, so nothing the session starts inherits it.

<a id="interface-childEnv"></a>

**`childEnv`** · `pi-host/src/host/local/env.ts:41-50` · function · ×1 files · ×2 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a Pi child gets. Pi's own update check is off, the version is pinned.

<a id="interface-gatewayEnv"></a>

**`gatewayEnv`** · `pi-host/src/host/local/env.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function gatewayEnv(gatewayPort: number, gatewayToken: string): Record<string, string>
```

What a local child's `gateway-provider` extension reads: this pi-host's `/v1` and the gateway-only token (C1, D17).

<a id="interface-sandboxEnv"></a>

**`sandboxEnv`** · `pi-host/src/host/local/env.ts:68-76` · function · ×1 files · ×1 uses

```ts
export function sandboxEnv(gatewayToken: string, env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The environment of a sandboxed child's `agent-sandbox` process: the C4 basics plus the gateway-only token (C1).
