# `genai-host/src/tools/secrets.ts`

The request_secret and list_secrets MCP tools; neither ever returns a secret value.

list_secrets names the allow-list entries the calling role may use (global secrets.env narrowed by roles/<role>.secrets); request_secret asks the user per thread and returns a handle.

Consumes:
- deps.secrets (host.ts secretStore)

Provides:
- secretTools factory

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`secretTools`](#interface-secretTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/secrets.ts:11` |

<a id="interface-secretTools"></a>

**`secretTools`** · `genai-host/src/tools/secrets.ts:11` · constant · ×1 files · ×1 uses

```ts
export const secretTools: ToolFactory
```
