# `packages/agent-catalogues/src/vendorConnectors.ts`

The hand-picked list of remote MCP connectors that service vendors run themselves, offered in the store.

Each element names a server's address, how one signs in to it and the vendor's page about it.

Consumes:
- harness-bridge's `parseConnector`, which checks every definition

Provides:
- A whole catalogue of connectors under the label `Hand-picked`; loading one downloads nothing
- A version per connector that is a digest of its parsed definition, so a changed vendor page is no update

Invariants:
- A listed server is run by the service's vendor, does not limit who may connect, accepts `http://127.0.0.1:<port>/callback` for a browser sign-in, and its definition holds no secret or query string

Facts:
- Asana compares redirect addresses exactly, so its callback port 33419 must not change once the owner registered it
- The definitions are parsed when the catalogue is created, so one refused definition throws there

## Directory

- [`packages/agent-catalogues/src/`](../src.md)

## Imports

- [`packages/agent-catalogues/src/types.ts`](types.ts.md)

## Imported by

- [`packages/agent-catalogues/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`vendorConnectors`](#interface-vendorConnectors) | function | ×1 | ×1 |  | `packages/agent-catalogues/src/vendorConnectors.ts:232-251` |

<a id="interface-vendorConnectors"></a>

**`vendorConnectors`** · `packages/agent-catalogues/src/vendorConnectors.ts:232-251` · function · ×1 files · ×1 uses

```ts
export function vendorConnectors(): WholeCatalogue
```
