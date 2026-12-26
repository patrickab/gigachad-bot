# `src/frontend/components/ui/ComposerMicButton.tsx`

The composer's dictation button with its live transcript, and the class of the action row's round buttons. Apart from…

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useSpeechInput.ts`](../../hooks/useSpeechInput.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/Composer.tsx`](Composer.tsx.md)
- [`src/frontend/features/chat/ToolsMenu.tsx`](../../features/chat/ToolsMenu.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](../../features/conversation/composer/ComposerControls.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](../../features/mobile/MobileComposer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`COMPOSER_ICON_BUTTON`](#interface-COMPOSER_ICON_BUTTON) | constant | ×4 | ×3 | Round icon button of the composer's action row, e.g. its "+" and tools menus. | `src/frontend/components/ui/ComposerMicButton.tsx:10` |
| [`ComposerMicButton`](#interface-ComposerMicButton) | function | ×3 | ×3 | Dictation toggle that writes into `value`. | `src/frontend/components/ui/ComposerMicButton.tsx:21-51` |

<a id="interface-COMPOSER_ICON_BUTTON"></a>

**`COMPOSER_ICON_BUTTON`** · `src/frontend/components/ui/ComposerMicButton.tsx:10` · constant · ×4 files · ×3 uses

```tsx
export const COMPOSER_ICON_BUTTON
```

Round icon button of the composer's action row, e.g. its "+" and tools menus.

<a id="interface-ComposerMicButton"></a>

**`ComposerMicButton`** · `src/frontend/components/ui/ComposerMicButton.tsx:21-51` · function · ×3 files · ×3 uses

```tsx
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string; onValueChange: (value: string) => void; disabled?: boolean })
```

Dictation toggle that writes into `value`.

- Mic starts recording, the button turns into stop
- While recording, a panel above the composer card streams the transcript, settled words normal and tentative ones faint; nothing enters `value` yet
- `disabled` blocks starting only: a running recording can always be stopped
- Stop transcribes the last segment and appends the whole transcript to `value`
- The panel is positioned against the card, whose class is `relative`
