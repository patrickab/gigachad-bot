# `src/frontend/features/settings/ServerAddress.tsx`

The desktop app's server settings: the first-start prompt for the server address and the rows to change it or dev mode.

The desktop app has to be told which GigaChad server to connect to. On first start this prompt stands in for the whole app; later the address and the dev mode (running the server's own dev frontend) are changed in the settings menu.

Consumes:
- The platform layer, which stores the address and mode and restarts the app on success

Provides:
- A refused address or mode switch stays in the form with its reason

Invariants:
- Nothing here may call the backend: the prompt renders before any server is known
- Dev mode cannot be switched on while no server address is stored, since it loads that server's frontend

Facts:
- There is no success state to show: a stored change restarts the app so that every client reconnects

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/Switch.tsx`](../../components/ui/Switch.tsx.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppEntry.tsx`](../../app/_components/AppEntry.tsx.md)
- [`src/frontend/app/m/layout.tsx`](../../app/m/layout.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DesktopModeSetting`](#interface-DesktopModeSetting) | function | ×1 | ×1 | Settings row that shows whether the app runs the server's dev frontend and switches the mode; the app restarts. | `src/frontend/features/settings/ServerAddress.tsx:102-128` |
| [`ServerAddressForm`](#interface-ServerAddressForm) | function | ×1 | ×1 | Address input that stores what the user submits; the app restarts on success. | `src/frontend/features/settings/ServerAddress.tsx:22-52` |
| [`ServerAddressGate`](#interface-ServerAddressGate) | function | ×1 | ×2 | The phone UI, or the prompt while the app has no server address; for the browser only, the prerender knows no platform. | `src/frontend/features/settings/ServerAddress.tsx:60-62` |
| [`ServerAddressPrompt`](#interface-ServerAddressPrompt) | function | ×1 | ×1 | Full-window prompt for the server address, shown by the desktop app before it reaches any backend. | `src/frontend/features/settings/ServerAddress.tsx:65-78` |
| [`ServerAddressSetting`](#interface-ServerAddressSetting) | function | ×1 | ×1 | Settings row with the current server address and a form to change it; for the desktop app, where one is stored. | `src/frontend/features/settings/ServerAddress.tsx:81-99` |
| [`isServerAddressMissing`](#interface-isServerAddressMissing) | function | ×1 | ×2 | Whether this is the app before its first server address: nothing may call the backend yet. | `src/frontend/features/settings/ServerAddress.tsx:55-57` |

<a id="interface-DesktopModeSetting"></a>

**`DesktopModeSetting`** · `src/frontend/features/settings/ServerAddress.tsx:102-128` · function · ×1 files · ×1 uses

```tsx
export function DesktopModeSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string })
```

Settings row that shows whether the app runs the server's dev frontend and switches the mode; the app restarts.

<a id="interface-ServerAddressForm"></a>

**`ServerAddressForm`** · `src/frontend/features/settings/ServerAddress.tsx:22-52` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressForm({ initialAddress, autoFocus }: { initialAddress: string; autoFocus?: boolean })
```

Address input that stores what the user submits; the app restarts on success.

<a id="interface-ServerAddressGate"></a>

**`ServerAddressGate`** · `src/frontend/features/settings/ServerAddress.tsx:60-62` · function · ×1 files · ×2 uses

```tsx
export function ServerAddressGate({ children }: { children: ReactNode })
```

The phone UI, or the prompt while the app has no server address; for the browser only, the prerender knows no platform.

<a id="interface-ServerAddressPrompt"></a>

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:65-78` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Full-window prompt for the server address, shown by the desktop app before it reaches any backend.

<a id="interface-ServerAddressSetting"></a>

**`ServerAddressSetting`** · `src/frontend/features/settings/ServerAddress.tsx:81-99` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string })
```

Settings row with the current server address and a form to change it; for the desktop app, where one is stored.

<a id="interface-isServerAddressMissing"></a>

**`isServerAddressMissing`** · `src/frontend/features/settings/ServerAddress.tsx:55-57` · function · ×1 files · ×2 uses

```tsx
export function isServerAddressMissing(): boolean
```

Whether this is the app before its first server address: nothing may call the backend yet.
