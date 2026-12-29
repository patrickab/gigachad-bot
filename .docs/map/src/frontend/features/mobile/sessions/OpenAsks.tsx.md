# `src/frontend/features/mobile/sessions/OpenAsks.tsx`

Shows the questions agents wait on at the top of the phone's session list, each answered in a bottom sheet.

Consumes:
- The shared, polled list of open decision asks and the answer call

Provides:
- Answering with a listed option or typed text; nothing shows without open asks

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useOpenAsks.ts`](../../../hooks/useOpenAsks.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../../lib/domain/decisions.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](SessionsScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpenAsks`](#interface-OpenAsks) | function | ×1 | ×1 |  | `src/frontend/features/mobile/sessions/OpenAsks.tsx:13-28` |

<a id="interface-OpenAsks"></a>

**`OpenAsks`** · `src/frontend/features/mobile/sessions/OpenAsks.tsx:13-28` · function · ×1 files · ×1 uses

```tsx
export function OpenAsks()
```
