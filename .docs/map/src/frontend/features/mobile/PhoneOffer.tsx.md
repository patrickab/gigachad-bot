# `src/frontend/features/mobile/PhoneOffer.tsx`

Banner on the desktop start page that offers the phone layout on phone-sized touch screens.

Consumes:
- The device setting that remembers the dismissal

Provides:
- The way from the desktop page to the phone UI; there is no automatic redirect here

Facts:
- It needs both a narrow viewport and a coarse pointer, so a narrow desktop window never shows it
- The prerendered page never contains it, because the media query counts as false on the server

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/features/mobile/routes.ts`](routes.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/app/page.tsx`](../../app/page.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PhoneOffer`](#interface-PhoneOffer) | function | ×1 | ×1 | Banner offering the phone UI on phone-sized screens, until dismissed. | `src/frontend/features/mobile/PhoneOffer.tsx:26-51` |

<a id="interface-PhoneOffer"></a>

**`PhoneOffer`** · `src/frontend/features/mobile/PhoneOffer.tsx:26-51` · function · ×1 files · ×1 uses

```tsx
export function PhoneOffer()
```

Banner offering the phone UI on phone-sized screens, until dismissed.
