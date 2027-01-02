# `src/frontend/lib/settings/phoneStart.ts`

A phone's choice of the phone UI: what counts as a phone, where the choice is stored, and the inline head script that…

## Directory

- [`src/frontend/lib/settings/`](../settings.md)

## Imported by

- [`src/frontend/app/layout.tsx`](../../app/layout.tsx.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](../../features/mobile/PhoneOffer.tsx.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](deviceSettings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PHONE_QUERY`](#interface-PHONE_QUERY) | constant | ×1 | ×2 |  | `src/frontend/lib/settings/phoneStart.ts:4` |
| [`PHONE_UI_CHOICE_KEY`](#interface-PHONE_UI_CHOICE_KEY) | constant | ×1 | ×1 |  | `src/frontend/lib/settings/phoneStart.ts:5` |
| [`phoneStartScript`](#interface-phoneStartScript) | function | ×1 | ×1 | The inline script; `basePath` is the one the app is served at, `phoneStart` the phone UI's first page under it. | `src/frontend/lib/settings/phoneStart.ts:14-17` |

<a id="interface-PHONE_QUERY"></a>

**`PHONE_QUERY`** · `src/frontend/lib/settings/phoneStart.ts:4` · constant · ×1 files · ×2 uses

```ts
export const PHONE_QUERY
```

<a id="interface-PHONE_UI_CHOICE_KEY"></a>

**`PHONE_UI_CHOICE_KEY`** · `src/frontend/lib/settings/phoneStart.ts:5` · constant · ×1 files · ×1 uses

```ts
export const PHONE_UI_CHOICE_KEY
```

<a id="interface-phoneStartScript"></a>

**`phoneStartScript`** · `src/frontend/lib/settings/phoneStart.ts:14-17` · function · ×1 files · ×1 uses

```ts
export function phoneStartScript(basePath: string, phoneStart: string): string
```

The inline script; `basePath` is the one the app is served at, `phoneStart` the phone UI's first page under it.
