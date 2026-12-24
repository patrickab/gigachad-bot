# `src/frontend/features/chat/composer/ToolMenuItem.tsx`

Rows and section headings of the message box's tool menu, each row a switch.

Provides:
- A toggle row and a titled group of rows

Facts:
- The check mark carries the on state, not a color, because the palette is monochrome

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/ComposerControls.tsx`](ComposerControls.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolMenuItem`](#interface-ToolMenuItem) | function | ×1 | ×1 | A toggle row in the composer's tool menu: icon and label on the left, a quiet check on the right when on. The check,… | `src/frontend/features/chat/composer/ToolMenuItem.tsx:16-29` |
| [`ToolMenuSection`](#interface-ToolMenuSection) | function | ×1 | ×2 | Groups menu rows under a small tracked-out label. | `src/frontend/features/chat/composer/ToolMenuItem.tsx:32-39` |

<a id="interface-ToolMenuItem"></a>

**`ToolMenuItem`** · `src/frontend/features/chat/composer/ToolMenuItem.tsx:16-29` · function · ×1 files · ×1 uses

```tsx
export function ToolMenuItem({ icon: Icon, label, active, onClick }: ToolMenuItemProps)
```

A toggle row in the composer's tool menu: icon and label on the left, a quiet check on the right when on.
 The check, not a tint, carries the state, so it reads on a monochrome palette.

<a id="interface-ToolMenuSection"></a>

**`ToolMenuSection`** · `src/frontend/features/chat/composer/ToolMenuItem.tsx:32-39` · function · ×1 files · ×2 uses

```tsx
export function ToolMenuSection({ title, children }: { title: string; children: ReactNode })
```

Groups menu rows under a small tracked-out label.
