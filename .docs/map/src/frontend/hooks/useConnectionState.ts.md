# `src/frontend/hooks/useConnectionState.ts`

The data layer's connection health for React: what the ambient indicators show and composers block on.

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)

## Imported by

- [`src/frontend/components/ui/ConnectionStatus.tsx`](../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](../features/chat/composer/ChatInput.tsx.md)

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
