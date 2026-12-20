# `pi-host/src/tools/childEnv.ts`

The environment a tool process or pi-host's `pi --version` inherits: an allowlist over pi-host's own environment.

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)
- [`pi-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`pi-host/src/tools/process.ts`](process.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`childEnv`](#interface-childEnv) | function | ×3 | ×5 | The allowlisted environment a child gets. Pi's own update check is off. | `pi-host/src/tools/childEnv.ts:40-49` |

<a id="interface-childEnv"></a>

**`childEnv`** · `pi-host/src/tools/childEnv.ts:40-49` · function · ×3 files · ×5 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a child gets. Pi's own update check is off.
