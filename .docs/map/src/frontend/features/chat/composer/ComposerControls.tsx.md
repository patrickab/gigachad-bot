# `src/frontend/features/chat/composer/ComposerControls.tsx`

The message box's two menus: "+" for attaching things and the switches for the chat's tools.

Consumes:
- The tool table and the enabled tools of the tab's chat

Provides:
- The attach menu and the tools menu

Facts:
- The attach menu closes before it runs an entry, the tools menu stays open while toggling

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/components/ui/Composer.tsx`](../../../components/ui/Composer.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](../EnabledToolsContext.tsx.md)
- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/chat/composer/ToolMenuItem.tsx`](ToolMenuItem.tsx.md)
- [`src/frontend/features/chat/tools.ts`](../tools.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachMenu`](#interface-AttachMenu) | function | ×1 | ×1 | The composer's "+" menu; picking an entry closes it first. | `src/frontend/features/chat/composer/ComposerControls.tsx:16-40` |
| [`ToolsMenu`](#interface-ToolsMenu) | function | ×1 | ×1 | Toggles for gigachad's chat tools; it stays open while toggling. | `src/frontend/features/chat/composer/ComposerControls.tsx:43-64` |

<a id="interface-AttachMenu"></a>

**`AttachMenu`** · `src/frontend/features/chat/composer/ComposerControls.tsx:16-40` · function · ×1 files · ×1 uses

```tsx
export function AttachMenu({ items, disabled }: { items: (AttachMenuItem & { iconClassName?: string })[]; disabled?: boolean })
```

The composer's "+" menu; picking an entry closes it first.

<a id="interface-ToolsMenu"></a>

**`ToolsMenu`** · `src/frontend/features/chat/composer/ComposerControls.tsx:43-64` · function · ×1 files · ×1 uses

```tsx
export function ToolsMenu({ disabled }: { disabled?: boolean })
```

Toggles for gigachad's chat tools; it stays open while toggling.
