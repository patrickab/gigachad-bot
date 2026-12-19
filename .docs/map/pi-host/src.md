# `pi-host/src`

?

## Parent

- [`pi-host/`](../pi-host.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`catalog/`](src/catalog.md)       | ? |
| [`gateway/`](src/gateway.md)       | ? |
| [`host/`](src/host.md)             | ? |
| [`supervisor/`](src/supervisor.md) | ? |
| [`auth.ts`](src/auth.ts.md)        | Bearer tokens and Origin check (M5): loopback is no boundary. |
| [`factory.ts`](src/factory.ts.md)  | Runs the external agent-factory CLI once per request behind POST /factory/call and GET /factory/actions. |
| [`json.ts`](src/json.ts.md)        | True for a plain JSON object (not null, not an array). |
| [`media.ts`](src/media.ts.md)      | Content-addressed store for tool-result images, so frames and history carry a hash instead of inline base64. |
| [`routes.ts`](src/routes.ts.md)    | Parses /sessions/:id/&lt;action> paths and enforces each action's HTTP method. |
| [`server.ts`](src/server.ts.md)    | pi-host's Bun HTTP+WS server entry: auth, then gateway, media, engine bridge, supervisor, catalog, factory routes. |
| [`sidecar.ts`](src/sidecar.ts.md)  | Private session state, pin and profile marker (M19, M20, C6, G5) over a Host's sidecar operations. |

## Entry points

- [`pi-host/src/server.ts`](src/server.ts.md) — pi-host service
