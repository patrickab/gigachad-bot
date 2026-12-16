# `src/frontend/features/learn/LearnProvider.tsx`

?

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/learn/bridge.ts`](bridge.ts.md)
- [`src/frontend/features/learn/items.ts`](items.ts.md)
- [`src/frontend/features/learn/useLearnSessions.ts`](useLearnSessions.ts.md)
- [`src/frontend/hooks/useFrameAttachment.ts`](../../hooks/useFrameAttachment.ts.md)
- [`src/frontend/hooks/useFrameOverSlot.ts`](../../hooks/useFrameOverSlot.ts.md)
- [`src/frontend/hooks/useFrameThemeName.ts`](../../hooks/useFrameThemeName.ts.md)
- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/packages/chat-ui/src/learn-protocol.ts`](../../packages/chat-ui/src/learn-protocol.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/learn/LearnModel.tsx`](LearnModel.tsx.md)
- [`src/frontend/features/learn/LearnSessionLink.tsx`](LearnSessionLink.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](LearnSidebar.tsx.md)
- [`src/frontend/features/learn/LearnSurface.tsx`](LearnSurface.tsx.md)
- [`src/frontend/features/learn/useLearnPanels.ts`](useLearnPanels.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLearn`](#interface-useLearn) | function | ×5 | ×5 |  | `src/frontend/features/learn/LearnProvider.tsx:52-54` |
| [`useLearnFrameState`](#interface-useLearnFrameState) | function | ×4 | ×6 | The frame's latest `type` state since its last load (`IS_STATE`): the message or null, per session for `session-meta`. | `src/frontend/features/learn/LearnProvider.tsx:69-71` |
| [`useLearnDrive`](#interface-useLearnDrive) | function | ×3 | ×3 | Whether the shell may drive the frame: `"matched"` only when both run the same protocol version, `"mismatch"` asks for… | `src/frontend/features/learn/LearnProvider.tsx:81-83` |
| [`useLearnFrameEvent`](#interface-useLearnFrameEvent) | function | ×2 | ×2 | Call `listener` with every frame event of `type` (`model-open`, `chrome-key`), always its latest render's version. | `src/frontend/features/learn/LearnProvider.tsx:74-78` |
| [`LearnProvider`](#interface-LearnProvider) | function | ×1 | ×2 | Own LearnHarness's single frame, shared by every learn tab. | `src/frontend/features/learn/LearnProvider.tsx:124-234` |
| [`LearnFrameAttachment`](#interface-LearnFrameAttachment) | interface | ×0 | ×0 | The learn tab currently showing the shared frame. | `src/frontend/features/learn/LearnProvider.tsx:20-27` |
| [`LearnFrameStatus`](#interface-LearnFrameStatus) | type | ×0 | ×0 |  | `src/frontend/features/learn/LearnProvider.tsx:17` |

<a id="interface-useLearn"></a>

**`useLearn`** · `src/frontend/features/learn/LearnProvider.tsx:52-54` · function · ×5 files · ×5 uses

```tsx
export function useLearn(): LearnContextValue
```

<a id="interface-useLearnFrameState"></a>

**`useLearnFrameState`** · `src/frontend/features/learn/LearnProvider.tsx:69-71` · function · ×4 files · ×6 uses

```tsx
export function useLearnFrameState<Type extends LearnStateType>(type: Type): LearnFrameState<Type>
```

The frame's latest `type` state since its last load (`IS_STATE`): the message or null, per session for `session-meta`.

<a id="interface-useLearnDrive"></a>

**`useLearnDrive`** · `src/frontend/features/learn/LearnProvider.tsx:81-83` · function · ×3 files · ×3 uses

```tsx
export function useLearnDrive(): LearnDrive
```

Whether the shell may drive the frame: `"matched"` only when both run the same protocol version, `"mismatch"` asks for a LearnHarness restart.

<a id="interface-useLearnFrameEvent"></a>

**`useLearnFrameEvent`** · `src/frontend/features/learn/LearnProvider.tsx:74-78` · function · ×2 files · ×2 uses

```tsx
export function useLearnFrameEvent<Type extends LearnEventType>(type: Type, listener: (message: LearnFrameMessageOf<Type>) => void): void
```

Call `listener` with every frame event of `type` (`model-open`, `chrome-key`), always its latest render's version.

<a id="interface-LearnProvider"></a>

**`LearnProvider`** · `src/frontend/features/learn/LearnProvider.tsx:124-234` · function · ×1 files · ×2 uses

```tsx
export function LearnProvider({ onOpenItem, children }: { onOpenItem: OpenItem; children: ReactNode })
```

Own LearnHarness's single frame, shared by every learn tab.

- Mounted on the first attach and laid over the active learn tab's slot, tabs switch it by message (`bridge.ts`), never by reload
- Host logins only: without a frame URL nothing mounts and no session is read
- Keeps the frame's replayed state for `useLearnFrameState`, hands its events to `useLearnFrameEvent`, drive messages go
  out through `sendToLearnFrame` once `useLearnDrive()` reports a version-matched frame

<a id="interface-LearnFrameAttachment"></a>

**`LearnFrameAttachment`** · `src/frontend/features/learn/LearnProvider.tsx:20-27` · interface · ×0 files · ×0 uses

```tsx
export interface LearnFrameAttachment
```

The learn tab currently showing the shared frame.

<a id="interface-LearnFrameStatus"></a>

**`LearnFrameStatus`** · `src/frontend/features/learn/LearnProvider.tsx:17` · type · ×0 files · ×0 uses

```tsx
export type LearnFrameStatus
```
