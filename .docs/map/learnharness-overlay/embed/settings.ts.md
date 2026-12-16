# `learnharness-overlay/embed/settings.ts`

The Providers settings section stays hidden: provider keys live in gigachad-bot and reach LearnHarness through the…

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imported by

- [`learnharness-overlay/embed/bridge.tsx`](bridge.tsx.md)
- [`learnharness-overlay/embed/chrome.tsx`](chrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LANDING_SECTION_SELECTOR`](#interface-LANDING_SECTION_SELECTOR) | constant | ×1 | ×1 |  | `learnharness-overlay/embed/settings.ts:10` |
| [`guardSettingsDialog`](#interface-guardSettingsDialog) | function | ×1 | ×1 | Keep every settings dialog off the hidden section, returns the stop. | `learnharness-overlay/embed/settings.ts:25-30` |
| [`HIDDEN_SECTION_SELECTOR`](#interface-HIDDEN_SECTION_SELECTOR) | constant | ×0 | ×0 | The Providers settings section stays hidden: provider keys live in gigachad-bot and reach LearnHarness through the… | `learnharness-overlay/embed/settings.ts:9` |
| [`leaveHiddenSection`](#interface-leaveHiddenSection) | function | ×0 | ×0 | Switch an open settings dialog from the hidden section to the landing section, true when it did. | `learnharness-overlay/embed/settings.ts:17-22` |

<a id="interface-LANDING_SECTION_SELECTOR"></a>

**`LANDING_SECTION_SELECTOR`** · `learnharness-overlay/embed/settings.ts:10` · constant · ×1 files · ×1 uses

```ts
export const LANDING_SECTION_SELECTOR
```

<a id="interface-guardSettingsDialog"></a>

**`guardSettingsDialog`** · `learnharness-overlay/embed/settings.ts:25-30` · function · ×1 files · ×1 uses

```ts
export function guardSettingsDialog(doc: Document = document): () => void
```

Keep every settings dialog off the hidden section, returns the stop.

<a id="interface-HIDDEN_SECTION_SELECTOR"></a>

**`HIDDEN_SECTION_SELECTOR`** · `learnharness-overlay/embed/settings.ts:9` · constant · ×0 files · ×0 uses

```ts
export const HIDDEN_SECTION_SELECTOR
```

The Providers settings section stays hidden: provider keys live in gigachad-bot and reach LearnHarness through the
pi-host's completion gateway only. `custom/theme/settings.css` hides its nav item and content, this moves the dialog off it.

Upstream's settings dialog opens on Providers by default and some callers deep-link to it (setup flow, dictation
error). Its section state is private, so whenever the hidden nav item becomes the current one, the visible
`LANDING_SECTION` is clicked instead, before the browser paints.

<a id="interface-leaveHiddenSection"></a>

**`leaveHiddenSection`** · `learnharness-overlay/embed/settings.ts:17-22` · function · ×0 files · ×0 uses

```ts
export function leaveHiddenSection(doc: SettingsDocument): boolean
```

Switch an open settings dialog from the hidden section to the landing section, true when it did.
