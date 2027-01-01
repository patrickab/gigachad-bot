# `src/frontend/components/ui/ComposerMicButton.tsx`

Dictation button of a message box, with the live transcript shown above it.

Consumes:
- The speech input hook

Provides:
- Start and stop of dictation that appends on stop to the given text, or to what a given function answers at that moment
- The shared style of composer icon buttons

Facts:
- `disabled` blocks starting only, so a running recording can be stopped
- The transcript panel is placed above the nearest positioned ancestor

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
| [`COMPOSER_ICON_BUTTON`](#interface-COMPOSER_ICON_BUTTON) | constant | ×4 | ×3 |  | `src/frontend/components/ui/ComposerMicButton.tsx:8` |
| [`ComposerMicButton`](#interface-ComposerMicButton) | function | ×3 | ×3 | Starts and stops a dictation. The transcript streams in a panel above the nearest positioned ancestor and is appended… | `src/frontend/components/ui/ComposerMicButton.tsx:14-44` |

<a id="interface-COMPOSER_ICON_BUTTON"></a>

**`COMPOSER_ICON_BUTTON`** · `src/frontend/components/ui/ComposerMicButton.tsx:8` · constant · ×4 files · ×3 uses

```tsx
export const COMPOSER_ICON_BUTTON
```

<a id="interface-ComposerMicButton"></a>

**`ComposerMicButton`** · `src/frontend/components/ui/ComposerMicButton.tsx:14-44` · function · ×3 files · ×3 uses

```tsx
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string | (() => string); onValueChange: (value: string) => void; disabled?: boolean })
```

Starts and stops a dictation. The transcript streams in a panel above the nearest positioned ancestor and is appended
to `value` (or what it answers then) on stop. `disabled` blocks starting only: a running recording can always be stopped.
