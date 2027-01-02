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
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/platform/index.ts`](../../lib/platform/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppEntry.tsx`](../../app/_components/AppEntry.tsx.md)
- [`src/frontend/app/m/layout.tsx`](../../app/m/layout.tsx.md)
- [`src/frontend/features/mobile/MobileClient.tsx`](../mobile/MobileClient.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isServerAddressMissing`](#interface-isServerAddressMissing) | function | ×2 | ×3 | While true, nothing may call the backend | `src/frontend/features/settings/ServerAddress.tsx:45-47` |
| [`DesktopModeSetting`](#interface-DesktopModeSetting) | function | ×1 | ×1 |  | `src/frontend/features/settings/ServerAddress.tsx:90-107` |
| [`ServerAddressForm`](#interface-ServerAddressForm) | function | ×1 | ×1 |  | `src/frontend/features/settings/ServerAddress.tsx:16-42` |
| [`ServerAddressGate`](#interface-ServerAddressGate) | function | ×1 | ×2 | Client only: the prerender knows no platform | `src/frontend/features/settings/ServerAddress.tsx:50-52` |
| [`ServerAddressPrompt`](#interface-ServerAddressPrompt) | function | ×1 | ×1 | Renders before any backend is known: must not call one | `src/frontend/features/settings/ServerAddress.tsx:55-68` |
| [`ServerAddressSetting`](#interface-ServerAddressSetting) | function | ×1 | ×1 |  | `src/frontend/features/settings/ServerAddress.tsx:70-88` |

<a id="interface-isServerAddressMissing"></a>

**`isServerAddressMissing`** · `src/frontend/features/settings/ServerAddress.tsx:45-47` · function · ×2 files · ×3 uses

```tsx
export function isServerAddressMissing(): boolean
```

While true, nothing may call the backend

<a id="interface-DesktopModeSetting"></a>

**`DesktopModeSetting`** · `src/frontend/features/settings/ServerAddress.tsx:90-107` · function · ×1 files · ×1 uses

```tsx
export function DesktopModeSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string })
```

<a id="interface-ServerAddressForm"></a>

**`ServerAddressForm`** · `src/frontend/features/settings/ServerAddress.tsx:16-42` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressForm({ initialAddress, autoFocus }: { initialAddress: string; autoFocus?: boolean })
```

<a id="interface-ServerAddressGate"></a>

**`ServerAddressGate`** · `src/frontend/features/settings/ServerAddress.tsx:50-52` · function · ×1 files · ×2 uses

```tsx
export function ServerAddressGate({ children }: { children: ReactNode })
```

Client only: the prerender knows no platform

<a id="interface-ServerAddressPrompt"></a>

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:55-68` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Renders before any backend is known: must not call one

<a id="interface-ServerAddressSetting"></a>

**`ServerAddressSetting`** · `src/frontend/features/settings/ServerAddress.tsx:70-88` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressSetting({ rowClassName, labelClassName }: { rowClassName: string; labelClassName: string })
```
