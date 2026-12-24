# `src/frontend/components/ui/ConnectionStatus.tsx`

Small status line telling the user the backend connection is connecting, reconnecting or offline.

Consumes:
- The data layer's combined connection state

Provides:
- Renders nothing while the connection is open, so it can stay mounted anywhere

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](StatusDot.tsx.md)
- [`src/frontend/hooks/useConnectionState.ts`](../../hooks/useConnectionState.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/MobileScreen.tsx`](../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConnectionStatus`](#interface-ConnectionStatus) | function | ×2 | ×2 | The connection state as a small status line: dot and word, nothing while the backend is reachable. | `src/frontend/components/ui/ConnectionStatus.tsx:16-25` |

<a id="interface-ConnectionStatus"></a>

**`ConnectionStatus`** · `src/frontend/components/ui/ConnectionStatus.tsx:16-25` · function · ×2 files · ×2 uses

```tsx
export function ConnectionStatus({ className }: { className?: string })
```

The connection state as a small status line: dot and word, nothing while the backend is reachable.
