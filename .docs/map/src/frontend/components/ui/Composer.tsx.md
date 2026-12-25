# `src/frontend/components/ui/Composer.tsx`

The message card users type prompts into, with its dictation and send/stop buttons.

Simpler chats use the whole card; the main chat input and the phone's message field reuse parts of it, so the buttons look and behave alike.

Consumes:
- The draft editor (CodeMirror with KaTeX previews) for text entry and the speech input hook for dictation

Provides:
- Send, busy and stop states in one button; the key and the button are both blocked while nothing can be sent
- Dictation that streams a preview above the card and adds the transcript to the draft only on stop

Invariants:
- The dictation button must sit inside a `relative` card: its transcript panel is placed against it

Facts:
- The file imports the draft editor statically, so importing any part of it, such as the mic button alone, bundles the editor and its libraries
- Disabling blocks starting a dictation but never stopping a running one
- A disabled composer stays editable while a reply streams, so the next message can be typed

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/ComposerEditor.tsx`](ComposerEditor.tsx.md)
- [`src/frontend/hooks/useSpeechInput.ts`](../../hooks/useSpeechInput.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/AssistantChat.tsx`](../content/AssistantChat.tsx.md)
- [`src/frontend/features/chat/ToolsMenu.tsx`](../../features/chat/ToolsMenu.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](../../features/conversation/composer/ComposerControls.tsx.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../../features/factory/AgentPanel.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../../features/mobile/MobileComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`COMPOSER_ICON_BUTTON`](#interface-COMPOSER_ICON_BUTTON) | constant | ×3 | ×3 | Round icon button of the composer's action row, e.g. its "+" and tools menus. | `src/frontend/components/ui/Composer.tsx:12` |
| [`Composer`](#interface-Composer) | function | ×2 | ×3 | Message card: growing draft editor over an action row with dictation and send/stop. | `src/frontend/components/ui/Composer.tsx:39-84` |
| [`ComposerMicButton`](#interface-ComposerMicButton) | function | ×2 | ×2 | Dictation toggle that writes into `value`. | `src/frontend/components/ui/Composer.tsx:95-125` |
| [`COMPOSER_CARD_CLASS`](#interface-COMPOSER_CARD_CLASS) | constant | ×1 | ×1 | The composer's card around its draft and action row. It shares the cards' fill and floats over the turns like the… | `src/frontend/components/ui/Composer.tsx:19` |
| [`ComposerSendButton`](#interface-ComposerSendButton) | function | ×1 | ×1 | Stop while streaming, a spinner while `busy`, send otherwise; `ready` already includes "not disabled". `hasFollowUp`… | `src/frontend/components/ui/Composer.tsx:128-148` |

<a id="interface-COMPOSER_ICON_BUTTON"></a>

**`COMPOSER_ICON_BUTTON`** · `src/frontend/components/ui/Composer.tsx:12` · constant · ×3 files · ×3 uses

```tsx
export const COMPOSER_ICON_BUTTON
```

Round icon button of the composer's action row, e.g. its "+" and tools menus.

<a id="interface-Composer"></a>

**`Composer`** · `src/frontend/components/ui/Composer.tsx:39-84` · function · ×2 files · ×3 uses

```tsx
export function Composer({
  value, onValueChange, onSubmit, onStop, label, placeholder, disabled = false, isStreaming = false, busy = false,
  canSend = value.trim().length > 0, onPaste, leading, children,
}: {
  value: string
  onValueChange: (value: string) => void
  onSubmit: () => void
  onStop?: () => void
  label?: string
  placeholder?: string
  disabled?: boolean
  isStreaming?: boolean
  busy?: boolean
  canSend?: boolean
  /** Runs before the editor's own paste, preventing it takes the paste over. */
  onPaste?: (event: ClipboardEvent<HTMLElement>) => void
  leading?: ReactNode
  children?: ReactNode
})
```

Message card: growing draft editor over an action row with dictation and send/stop.

- Enter (or Ctrl+Enter, Alt+Enter) submits, Shift+Enter adds a line
- `leading` adds action-row controls on the left
- `busy` shows a spinner instead of send, e.g. while an attachment is extracted
- `canSend` defaults to a non-blank `value`
- `children` render at the card's top, for overlays like a completion menu

<a id="interface-ComposerMicButton"></a>

**`ComposerMicButton`** · `src/frontend/components/ui/Composer.tsx:95-125` · function · ×2 files · ×2 uses

```tsx
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string; onValueChange: (value: string) => void; disabled?: boolean })
```

Dictation toggle that writes into `value`.

- Mic starts recording, the button turns into stop
- While recording, a panel above the composer card streams the transcript, settled words normal and tentative ones faint; nothing enters `value` yet
- `disabled` blocks starting only: a running recording can always be stopped
- Stop transcribes the last segment and appends the whole transcript to `value`
- The panel is positioned against the card, whose class is `relative`

<a id="interface-COMPOSER_CARD_CLASS"></a>

**`COMPOSER_CARD_CLASS`** · `src/frontend/components/ui/Composer.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_CARD_CLASS
```

The composer's card around its draft and action row. It shares the cards' fill and floats over the turns like the running-agents popover: a hairline edge, a top highlight and a strong soft shadow; focus strengthens both.

<a id="interface-ComposerSendButton"></a>

**`ComposerSendButton`** · `src/frontend/components/ui/Composer.tsx:128-148` · function · ×1 files · ×1 uses

```tsx
export function ComposerSendButton({ isStreaming, busy, ready, hasFollowUp = false, onStop, onSend }: { isStreaming?: boolean; busy?: boolean; ready: boolean; hasFollowUp?: boolean; onStop?: () => void; onSend: () => void })
```

Stop while streaming, a spinner while `busy`, send otherwise; `ready` already includes "not disabled". `hasFollowUp` names Alt+Enter in the tooltip.
