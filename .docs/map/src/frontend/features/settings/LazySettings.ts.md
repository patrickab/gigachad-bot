# `src/frontend/features/settings/LazySettings.ts`

Loads the prompt editor, model settings, store and machines window on demand, outside the start page's bundle.

Consumes:
- The store's window and its list of tabs, both from `features/store/`

Provides:
- On-demand versions of the four views, rendered in the browser only
- The store already filled with the app's tabs: a caller passes only what happens on closing

Invariants:
- Start-page code reaches these views only through this file: a static import of one puts it back into the start page's bundle

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/features/settings/MachinesWindow.tsx`](MachinesWindow.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](PromptEditor.tsx.md)
- [`src/frontend/features/settings/VaultAccessWindow.tsx`](VaultAccessWindow.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](../store/StoreWindow.tsx.md)
- [`src/frontend/features/store/storeTabs.ts`](../store/storeTabs.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](ModelDropdown.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyMachinesWindow`](#interface-LazyMachinesWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:30-33` |
| [`LazyModelSettingsPanel`](#interface-LazyModelSettingsPanel) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:12-15` |
| [`LazyPromptEditor`](#interface-LazyPromptEditor) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:7-10` |
| [`LazyStoreWindow`](#interface-LazyStoreWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:17-23` |
| [`LazyVaultAccessWindow`](#interface-LazyVaultAccessWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:25-28` |

<a id="interface-LazyMachinesWindow"></a>

**`LazyMachinesWindow`** · `src/frontend/features/settings/LazySettings.ts:30-33` · constant · ×1 files · ×1 uses

```ts
export const LazyMachinesWindow
```

<a id="interface-LazyModelSettingsPanel"></a>

**`LazyModelSettingsPanel`** · `src/frontend/features/settings/LazySettings.ts:12-15` · constant · ×1 files · ×1 uses

```ts
export const LazyModelSettingsPanel
```

<a id="interface-LazyPromptEditor"></a>

**`LazyPromptEditor`** · `src/frontend/features/settings/LazySettings.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyPromptEditor
```

<a id="interface-LazyStoreWindow"></a>

**`LazyStoreWindow`** · `src/frontend/features/settings/LazySettings.ts:17-23` · constant · ×1 files · ×1 uses

```ts
export const LazyStoreWindow
```

<a id="interface-LazyVaultAccessWindow"></a>

**`LazyVaultAccessWindow`** · `src/frontend/features/settings/LazySettings.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazyVaultAccessWindow
```
