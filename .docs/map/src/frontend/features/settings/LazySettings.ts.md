# `src/frontend/features/settings/LazySettings.ts`

?

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/PiPackageGallery.tsx`](PiPackageGallery.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](PromptEditor.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](ModelDropdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyModelSettingsPanel`](#interface-LazyModelSettingsPanel) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:11-14` |
| [`LazyPiPackageGallery`](#interface-LazyPiPackageGallery) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:16-19` |
| [`LazyPromptEditor`](#interface-LazyPromptEditor) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's… | `src/frontend/features/settings/LazySettings.ts:6-9` |

<a id="interface-LazyModelSettingsPanel"></a>

**`LazyModelSettingsPanel`** · `src/frontend/features/settings/LazySettings.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyModelSettingsPanel
```

<a id="interface-LazyPiPackageGallery"></a>

**`LazyPiPackageGallery`** · `src/frontend/features/settings/LazySettings.ts:16-19` · constant · ×1 files · ×1 uses

```ts
export const LazyPiPackageGallery
```

<a id="interface-LazyPromptEditor"></a>

**`LazyPromptEditor`** · `src/frontend/features/settings/LazySettings.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPromptEditor
```

Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's bundle.
