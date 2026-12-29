# `src/frontend/features/chat/ToolsMenu.tsx`

Menu of the chat's message box that switches the chat tools on and off.

Consumes:
- The tab's chat tools, which are enabled and how to toggle one (`useEnabledTools`)
- The panel look shared by the message box's menus

Provides:
- The menu stays open while tools are toggled

Facts:
- A check mark, not a tint, shows that a tool is on, so it reads on a monochrome palette

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/ui/ComposerMicButton.tsx`](../../components/ui/ComposerMicButton.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](useEnabledTools.ts.md)
- [`src/frontend/features/conversation/composer/ComposerControls.tsx`](../conversation/composer/ComposerControls.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolsMenu`](#interface-ToolsMenu) | function | ×1 | ×1 |  | `src/frontend/features/chat/ToolsMenu.tsx:44-65` |

<a id="interface-ToolsMenu"></a>

**`ToolsMenu`** · `src/frontend/features/chat/ToolsMenu.tsx:44-65` · function · ×1 files · ×1 uses

```tsx
export function ToolsMenu({ disabled }: { disabled?: boolean })
```
