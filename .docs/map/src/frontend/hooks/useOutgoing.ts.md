# `src/frontend/hooks/useOutgoing.ts`

Holds a message a document sends to its chat until the chat's thread can take it, or gives it back.

Consumes:
- The owner's way to open the chat and whether it is open or failed

Provides:
- A submit that resolves with whether the thread took the text and rejects when the chat could not open
- A claim so that only one view sends the message

State:
- The pending message in component state

Facts:
- Closing the chat, a failed open or unmounting gives the message back

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../features/workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../features/workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../features/workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OutgoingText`](#interface-OutgoingText) | interface | ×5 | ×6 |  | `src/frontend/hooks/useOutgoing.ts:12-15` |
| [`Opening`](#interface-Opening) | type | ×3 | ×6 | How bringing a chat into view went: `true` at once, else whether it came, once that is decided. | `src/frontend/hooks/useOutgoing.ts:24` |
| [`useOutgoing`](#interface-useOutgoing) | function | ×2 | ×2 | `isOpen` is whether the chat shows. One closed before it could send, that was refused its place, or that failed to open… | `src/frontend/hooks/useOutgoing.ts:32-68` |
| [`useRefusedOutgoing`](#interface-useRefusedOutgoing) | function | ×1 | ×2 | Gives `outgoing` back when the chat it waits for `hasFailed` to open. | `src/frontend/hooks/useOutgoing.ts:27-29` |
| [`Outgoing`](#interface-Outgoing) | interface | ×0 | ×0 |  | `src/frontend/hooks/useOutgoing.ts:17-21` |
| [`WaitingMessage`](#interface-WaitingMessage) | interface | ×0 | ×0 |  | `src/frontend/hooks/useOutgoing.ts:6-10` |

<a id="interface-OutgoingText"></a>

**`OutgoingText`** · `src/frontend/hooks/useOutgoing.ts:12-15` · interface · ×5 files · ×6 uses

```ts
export interface OutgoingText
```

<a id="interface-Opening"></a>

**`Opening`** · `src/frontend/hooks/useOutgoing.ts:24` · type · ×3 files · ×6 uses

```ts
export type Opening
```

How bringing a chat into view went: `true` at once, else whether it came, once that is decided.

<a id="interface-useOutgoing"></a>

**`useOutgoing`** · `src/frontend/hooks/useOutgoing.ts:32-68` · function · ×2 files · ×2 uses

```ts
export function useOutgoing({ isOpen, open, failure = null }: { isOpen: boolean; open: () => Opening; failure?: string | null }): Outgoing
```

`isOpen` is whether the chat shows. One closed before it could send, that was refused its place, or that failed to open for the reason `failure`, sends nothing.

<a id="interface-useRefusedOutgoing"></a>

**`useRefusedOutgoing`** · `src/frontend/hooks/useOutgoing.ts:27-29` · function · ×1 files · ×2 uses

```ts
export function useRefusedOutgoing(outgoing: OutgoingText | null, hasFailed: boolean)
```

Gives `outgoing` back when the chat it waits for `hasFailed` to open.

<a id="interface-Outgoing"></a>

**`Outgoing`** · `src/frontend/hooks/useOutgoing.ts:17-21` · interface · ×0 files · ×0 uses

```ts
export interface Outgoing
```

<a id="interface-WaitingMessage"></a>

**`WaitingMessage`** · `src/frontend/hooks/useOutgoing.ts:6-10` · interface · ×0 files · ×0 uses

```ts
export interface WaitingMessage
```
