# `genai-host/src/gateway/extension.ts`

Locates the Pi extension that makes a Pi child process use this genai-host as its model provider.

Consumes:
- The gateway-provider extension file in genai-host's extensions folder

Provides:
- The extension's absolute path, independent of the working directory

Facts:
- The path is built relative to this file, so moving this file or the extension breaks it; existence is not checked

## Directory

- [`genai-host/src/gateway/`](../gateway.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GATEWAY_EXTENSION`](#interface-GATEWAY_EXTENSION) | constant | ×0 | ×0 |  | `genai-host/src/gateway/extension.ts:4` |

<a id="interface-GATEWAY_EXTENSION"></a>

**`GATEWAY_EXTENSION`** · `genai-host/src/gateway/extension.ts:4` · constant · ×0 files · ×0 uses

```ts
export const GATEWAY_EXTENSION
```
