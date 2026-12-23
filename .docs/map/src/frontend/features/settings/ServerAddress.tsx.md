# `src/frontend/features/settings/ServerAddress.tsx`

The desktop app's server address and mode (contracts desktop-app, desktop-mode): the first-start prompt shown instead…

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppEntry.tsx`](../../app/_components/AppEntry.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DesktopModeSetting`](#interface-DesktopModeSetting) | function | ×1 | ×1 | Settings row that shows whether the app runs the server's dev frontend and switches the mode; the app restarts. | `src/frontend/features/settings/ServerAddress.tsx:91-117` |
| [`ServerAddressPrompt`](#interface-ServerAddressPrompt) | function | ×1 | ×1 | Full-window prompt for the server address, shown by the desktop app before it reaches any backend. | `src/frontend/features/settings/ServerAddress.tsx:54-67` |
| [`ServerAddressSetting`](#interface-ServerAddressSetting) | function | ×1 | ×1 | Settings row with the current server address and a form to change it; for the desktop app, where one is stored. | `src/frontend/features/settings/ServerAddress.tsx:70-88` |

<a id="interface-DesktopModeSetting"></a>

**`DesktopModeSetting`** · `src/frontend/features/settings/ServerAddress.tsx:91-117` · function · ×1 files · ×1 uses

```tsx
export function DesktopModeSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string })
```

Settings row that shows whether the app runs the server's dev frontend and switches the mode; the app restarts.

<a id="interface-ServerAddressPrompt"></a>

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:54-67` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Full-window prompt for the server address, shown by the desktop app before it reaches any backend.

<a id="interface-ServerAddressSetting"></a>

**`ServerAddressSetting`** · `src/frontend/features/settings/ServerAddress.tsx:70-88` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string })
```

Settings row with the current server address and a form to change it; for the desktop app, where one is stored.
