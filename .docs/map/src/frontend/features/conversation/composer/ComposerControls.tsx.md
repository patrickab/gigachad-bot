# `src/frontend/features/conversation/composer/ComposerControls.tsx`

The message box's "+" menu for adding attachments, and the panel look its menus share.

Consumes:
- The menu items from the message box, each a label, icon and action
- The shared popover menu

Provides:
- Choosing an item closes the menu before its action runs
- `COMPOSER_MENU_CLASS`, the panel style of the message box's menus

Facts:
- The menu shows the items it is given unfiltered; the `useHostAccess` import is unused

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/components/ui/ComposerMicButton.tsx`](../../../components/ui/ComposerMicButton.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ToolsMenu.tsx`](../../chat/ToolsMenu.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachMenu`](#interface-AttachMenu) | function | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ComposerControls.tsx:13-37` |
| [`COMPOSER_MENU_CLASS`](#interface-COMPOSER_MENU_CLASS) | constant | ×1 | ×1 |  | `src/frontend/features/conversation/composer/ComposerControls.tsx:11` |

<a id="interface-AttachMenu"></a>

**`AttachMenu`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:13-37` · function · ×1 files · ×1 uses

```tsx
export function AttachMenu({ items, disabled }: { items: (AttachMenuItem & { iconClassName?: string })[]; disabled?: boolean })
```

<a id="interface-COMPOSER_MENU_CLASS"></a>

**`COMPOSER_MENU_CLASS`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:11` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_MENU_CLASS
```
