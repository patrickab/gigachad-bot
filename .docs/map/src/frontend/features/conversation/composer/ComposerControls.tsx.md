# `src/frontend/features/conversation/composer/ComposerControls.tsx`

The composer's "+" menu for attaching, and the panel look its action menus share.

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
| [`AttachMenu`](#interface-AttachMenu) | function | ×1 | ×1 | The composer's "+" menu; picking an entry closes it first. | `src/frontend/features/conversation/composer/ComposerControls.tsx:15-39` |
| [`COMPOSER_MENU_CLASS`](#interface-COMPOSER_MENU_CLASS) | constant | ×1 | ×1 | The panel of a menu in the composer's action row. | `src/frontend/features/conversation/composer/ComposerControls.tsx:12` |

<a id="interface-AttachMenu"></a>

**`AttachMenu`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:15-39` · function · ×1 files · ×1 uses

```tsx
export function AttachMenu({ items, disabled }: { items: (AttachMenuItem & { iconClassName?: string })[]; disabled?: boolean })
```

The composer's "+" menu; picking an entry closes it first.

<a id="interface-COMPOSER_MENU_CLASS"></a>

**`COMPOSER_MENU_CLASS`** · `src/frontend/features/conversation/composer/ComposerControls.tsx:12` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_MENU_CLASS
```

The panel of a menu in the composer's action row.
