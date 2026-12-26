# `src/frontend/features/pi/HostPicker.tsx`

The host button (a computer icon) of a new session's composer: every host of the network (`/api/machines/hosts`), this…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/hostHandoff.ts`](../../lib/hostHandoff.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](AgentPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](PiWorkspacePicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`COMPOSER_PICKER_PANEL_CLASS`](#interface-COMPOSER_PICKER_PANEL_CLASS) | constant | ×3 | ×3 |  | `src/frontend/features/pi/HostPicker.tsx:20` |
| [`COMPOSER_PICKER_TRIGGER_CLASS`](#interface-COMPOSER_PICKER_TRIGGER_CLASS) | constant | ×3 | ×4 | Trigger and open list of every picker in a new session's composer row. | `src/frontend/features/pi/HostPicker.tsx:19` |
| [`HostPicker`](#interface-HostPicker) | function | ×2 | ×2 |  | `src/frontend/features/pi/HostPicker.tsx:22-24` |

<a id="interface-COMPOSER_PICKER_PANEL_CLASS"></a>

**`COMPOSER_PICKER_PANEL_CLASS`** · `src/frontend/features/pi/HostPicker.tsx:20` · constant · ×3 files · ×3 uses

```tsx
export const COMPOSER_PICKER_PANEL_CLASS
```

<a id="interface-COMPOSER_PICKER_TRIGGER_CLASS"></a>

**`COMPOSER_PICKER_TRIGGER_CLASS`** · `src/frontend/features/pi/HostPicker.tsx:19` · constant · ×3 files · ×4 uses

```tsx
export const COMPOSER_PICKER_TRIGGER_CLASS
```

Trigger and open list of every picker in a new session's composer row.

<a id="interface-HostPicker"></a>

**`HostPicker`** · `src/frontend/features/pi/HostPicker.tsx:22-24` · function · ×2 files · ×2 uses

```tsx
export function HostPicker(props: HostPickerProps)
```
