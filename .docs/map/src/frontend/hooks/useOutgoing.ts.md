# `src/frontend/hooks/useOutgoing.ts`

A message a document sends to its chat, whose panel opens for it: held until the thread is read, given back when it…

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../features/workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../features/workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OutgoingText`](#interface-OutgoingText) | interface | ×5 | ×6 | A message a document sends in its chat's thread, once that is read (`ThreadView`). | `src/frontend/hooks/useOutgoing.ts:7-13` |
| [`useOutgoing`](#interface-useOutgoing) | function | ×2 | ×2 | `isOpen` is whether the chat shows. One closed before it could send, or that failed to open for the reason `failure`,… | `src/frontend/hooks/useOutgoing.ts:27-50` |
| [`useRefusedOutgoing`](#interface-useRefusedOutgoing) | function | ×1 | ×2 | Gives `outgoing` back when the chat it waits for `hasFailed` to open. | `src/frontend/hooks/useOutgoing.ts:22-24` |
| [`Outgoing`](#interface-Outgoing) | interface | ×0 | ×0 |  | `src/frontend/hooks/useOutgoing.ts:15-19` |

<a id="interface-OutgoingText"></a>

**`OutgoingText`** · `src/frontend/hooks/useOutgoing.ts:7-13` · interface · ×5 files · ×6 uses

```ts
export interface OutgoingText
```

A message a document sends in its chat's thread, once that is read (`ThreadView`).

<a id="interface-useOutgoing"></a>

**`useOutgoing`** · `src/frontend/hooks/useOutgoing.ts:27-50` · function · ×2 files · ×2 uses

```ts
export function useOutgoing({ isOpen, open, failure = null }: { isOpen: boolean; open: () => void; failure?: string | null }): Outgoing
```

`isOpen` is whether the chat shows. One closed before it could send, or that failed to open for the reason `failure`, sends nothing.

<a id="interface-useRefusedOutgoing"></a>

**`useRefusedOutgoing`** · `src/frontend/hooks/useOutgoing.ts:22-24` · function · ×1 files · ×2 uses

```ts
export function useRefusedOutgoing(outgoing: OutgoingText | null, hasFailed: boolean)
```

Gives `outgoing` back when the chat it waits for `hasFailed` to open.

<a id="interface-Outgoing"></a>

**`Outgoing`** · `src/frontend/hooks/useOutgoing.ts:15-19` · interface · ×0 files · ×0 uses

```ts
export interface Outgoing
```
