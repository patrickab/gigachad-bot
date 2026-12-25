# `src/frontend/hooks/useConnectionState.ts`

React hooks that tell components how healthy the backend connection is and whether the backend is down

The ambient connection indicators show this state and the message composers block on it. It separates one failing live stream from a backend that is itself down.

Consumes:
- The data layer's aggregate stream state, which is the worst state of all its streams
- The data layer's reachability request, used to confirm an outage

Provides:
- The backend counts as down only when a stream is reconnecting or offline and a plain request also gets no answer within 3 seconds or a server error (5xx)

Invariants:
- No reachability check runs while every stream is up; while one is down it repeats 2 seconds after each answer

Facts:
- The connecting state is a page still loading and never counts as an outage
- The server render and the first hydration report the connection as open

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)

## Imported by

- [`src/frontend/components/ui/ConnectionStatus.tsx`](../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../features/conversation/composer/ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useConnectionState`](#interface-useConnectionState) | function | ×1 | ×1 | The aggregate state of the data layer's streams; `open` on the server and before hydration. | `src/frontend/hooks/useConnectionState.ts:11-13` |
| [`useIsBackendDown`](#interface-useIsBackendDown) | function | ×1 | ×1 | Whether the backend itself is down, not just one stream. | `src/frontend/hooks/useConnectionState.ts:21-46` |

<a id="interface-useConnectionState"></a>

**`useConnectionState`** · `src/frontend/hooks/useConnectionState.ts:11-13` · function · ×1 files · ×1 uses

```ts
export function useConnectionState(): ConnectionState
```

The aggregate state of the data layer's streams; `open` on the server and before hydration.

<a id="interface-useIsBackendDown"></a>

**`useIsBackendDown`** · `src/frontend/hooks/useConnectionState.ts:21-46` · function · ×1 files · ×1 uses

```ts
export function useIsBackendDown(): boolean
```

Whether the backend itself is down, not just one stream.

The aggregate state is the worst of all streams, so a single failing one only triggers the check: the backend counts
as down when it also leaves a request unanswered. Nothing is polled while every stream is up.
