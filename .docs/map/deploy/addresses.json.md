# `deploy/addresses.json`

The one list of local addresses and ports of the app's services, for development, production and shared ones.

Provides:
- Hosts and ports per profile for backend, genai-host, database and helper services, the preview port range and the tailnet ports

Facts:
- The development and production profiles use different ports, so both run on one host

## Directory

- [`deploy/`](../deploy.md)

## Imported by

- [`genai-host/src/engine/index.ts`](../genai-host/src/engine/index.ts.md)
- [`genai-host/src/gateway/completionBridge.ts`](../genai-host/src/gateway/completionBridge.ts.md)
- [`genai-host/src/tools/backend.ts`](../genai-host/src/tools/backend.ts.md)
- [`genai-host/src/tools/host.ts`](../genai-host/src/tools/host.ts.md)
- [`pi-extensions/tool-server-wake.ts`](../pi-extensions/tool-server-wake.ts.md)
- [`src/frontend/next.config.mjs`](../src/frontend/next.config.mjs.md)
- [`src/frontend/vitest.config.ts`](../src/frontend/vitest.config.ts.md)
