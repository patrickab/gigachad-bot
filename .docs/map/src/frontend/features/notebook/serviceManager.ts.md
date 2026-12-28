# `src/frontend/features/notebook/serviceManager.ts`

Connects the Jupyter client library to the backend's Jupyter proxy, for kernels and their sockets.

The notebook component talks to a Jupyter server through this connection. The backend stands in between under the same API, limited to kernels, kernelspecs, sessions, events and status calls, so the browser never sees the server's real token.

Consumes:
- The backend's `/jupyter/server/` proxy over HTTP and WebSocket
- API base URL and device header from the client data layer

Provides:
- A new service manager per call, which the caller must dispose because it keeps polling the proxy

Invariants:
- Every HTTP request carries the device headers, the WebSockets do not

Facts:
- The token `proxied` is a dummy: the proxy drops it and sends the server's own token instead
- It sits outside the client data layer by design, because the library owns its kernel sockets

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createNotebookServiceManager`](#interface-createNotebookServiceManager) | function | ×1 | ×1 |  | `src/frontend/features/notebook/serviceManager.ts:5-22` |

<a id="interface-createNotebookServiceManager"></a>

**`createNotebookServiceManager`** · `src/frontend/features/notebook/serviceManager.ts:5-22` · function · ×1 files · ×1 uses

```ts
export function createNotebookServiceManager(): ServiceManager
```
