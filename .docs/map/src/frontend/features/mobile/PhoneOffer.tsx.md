# `src/frontend/features/mobile/PhoneOffer.tsx`

The user's switch between desktop and phone UI: a banner offering the phone layout and the link back.

The banner shows on the desktop start page of a phone-sized touch screen until dismissed. Following it stores the phone UI as this device's choice, so that the app's bare address opens the phone UI from then on; the link back clears the choice.

Consumes:
- The device settings for the banner's dismissal and for the chosen phone UI
- The rule for what counts as a phone screen, shared with the start script of `lib/settings/phoneStart.ts`

Provides:
- The way from the desktop page to the phone UI, remembered as the device's choice
- While that choice is stored, a link to the desktop UI that clears it, shown in the phone's start screen

Facts:
- The redirect to the phone UI is not here: a script in the page head does it from the stored choice
- The link back is a plain `<a>` so that the page loads anew: the desktop page sets up its own data layer
- The banner needs both a narrow viewport and a coarse pointer, so a narrow desktop window does not show it
- The prerendered page never contains the banner, because the media query counts as false on the server

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/features/mobile/routes.ts`](routes.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](ui.tsx.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/settings/phoneStart.ts`](../../lib/settings/phoneStart.ts.md)

## Imported by

- [`src/frontend/app/page.tsx`](../../app/page.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](sessions/SessionsScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DesktopUiLink`](#interface-DesktopUiLink) | function | ×1 | ×1 | Shown while the phone UI is the stored choice. | `src/frontend/features/mobile/PhoneOffer.tsx:53-62` |
| [`PhoneOffer`](#interface-PhoneOffer) | function | ×1 | ×1 |  | `src/frontend/features/mobile/PhoneOffer.tsx:24-50` |

<a id="interface-DesktopUiLink"></a>

**`DesktopUiLink`** · `src/frontend/features/mobile/PhoneOffer.tsx:53-62` · function · ×1 files · ×1 uses

```tsx
export function DesktopUiLink()
```

Shown while the phone UI is the stored choice.

<a id="interface-PhoneOffer"></a>

**`PhoneOffer`** · `src/frontend/features/mobile/PhoneOffer.tsx:24-50` · function · ×1 files · ×1 uses

```tsx
export function PhoneOffer()
```
