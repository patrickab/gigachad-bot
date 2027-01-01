# `src/frontend/features/pi/OtherSessions.tsx`

A searchable list of sessions that began elsewhere, for a document's chat to go on with one of them.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OtherSessions`](#interface-OtherSessions) | function | ×1 | ×1 | Sessions of the checkout that holds `path` first, then the newest others, without the `linked` ones the document has… | `src/frontend/features/pi/OtherSessions.tsx:16-47` |

<a id="interface-OtherSessions"></a>

**`OtherSessions`** · `src/frontend/features/pi/OtherSessions.tsx:16-47` · function · ×1 files · ×1 uses

```tsx
export function OtherSessions({ path, linked, onPick }: { path: string; linked: readonly ThreadSummary[]; onPick: (threadId: string) => void })
```

Sessions of the checkout that holds `path` first, then the newest others, without the `linked` ones the document has already.
