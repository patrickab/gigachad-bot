# `src/frontend/features/pi/HostPicker.tsx`

Button in a new session's composer that opens another host's app, taking the draft's text along.

A host is another of the user's machines running the app; it opens its own checkout of the same repository name.

Consumes:
- The data layer's list of hosts, the composer draft and the hand-off address of a host
- The platform, for the native app's change of server

Provides:
- The host switch
- The shared trigger and panel styles of the composer row's pickers

Facts:
- It is hidden without host access, with fewer than two hosts or when none is marked current
- A browser navigates to the other host with repository name and draft text, images stay behind; the native app only changes its server, as it keeps drafts itself
- A host without an address to open shows as not reachable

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
| [`COMPOSER_PICKER_PANEL_CLASS`](#interface-COMPOSER_PICKER_PANEL_CLASS) | constant | ×3 | ×3 |  | `src/frontend/features/pi/HostPicker.tsx:16` |
| [`COMPOSER_PICKER_TRIGGER_CLASS`](#interface-COMPOSER_PICKER_TRIGGER_CLASS) | constant | ×3 | ×4 |  | `src/frontend/features/pi/HostPicker.tsx:15` |
| [`HostPicker`](#interface-HostPicker) | function | ×2 | ×2 | Hidden without host access and while there is no second host. | `src/frontend/features/pi/HostPicker.tsx:19-21` |

<a id="interface-COMPOSER_PICKER_PANEL_CLASS"></a>

**`COMPOSER_PICKER_PANEL_CLASS`** · `src/frontend/features/pi/HostPicker.tsx:16` · constant · ×3 files · ×3 uses

```tsx
export const COMPOSER_PICKER_PANEL_CLASS
```

<a id="interface-COMPOSER_PICKER_TRIGGER_CLASS"></a>

**`COMPOSER_PICKER_TRIGGER_CLASS`** · `src/frontend/features/pi/HostPicker.tsx:15` · constant · ×3 files · ×4 uses

```tsx
export const COMPOSER_PICKER_TRIGGER_CLASS
```

<a id="interface-HostPicker"></a>

**`HostPicker`** · `src/frontend/features/pi/HostPicker.tsx:19-21` · function · ×2 files · ×2 uses

```tsx
export function HostPicker(props: HostPickerProps)
```

Hidden without host access and while there is no second host.
