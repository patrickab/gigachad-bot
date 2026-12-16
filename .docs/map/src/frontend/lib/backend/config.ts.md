# `src/frontend/lib/backend/config.ts`

`NEXT_PUBLIC_API_BASE` as an absolute URL.

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imported by

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/notebook/serviceManager.ts`](../../features/notebook/serviceManager.ts.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/hooks/useGlassMode.ts`](../../hooks/useGlassMode.ts.md)
- [`src/frontend/lib/backend/api/http.ts`](api/http.ts.md)
- [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md)
- [`src/frontend/lib/backend/syncStream.ts`](syncStream.ts.md)
- [`src/frontend/lib/backend/urls.ts`](urls.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`getApiBase`](#interface-getApiBase) | function | ×5 | ×13 |  | `src/frontend/lib/backend/config.ts:20-22` |
| [`REASONING_LEVELS`](#interface-REASONING_LEVELS) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:24` |
| [`STORAGE_KEY_GLASS`](#interface-STORAGE_KEY_GLASS) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:27` |
| [`STORAGE_KEY_NEOVIM`](#interface-STORAGE_KEY_NEOVIM) | constant | ×1 | ×2 |  | `src/frontend/lib/backend/config.ts:28` |
| [`STORAGE_KEY_THEME`](#interface-STORAGE_KEY_THEME) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:26` |

<a id="interface-getApiBase"></a>

**`getApiBase`** · `src/frontend/lib/backend/config.ts:20-22` · function · ×5 files · ×13 uses

```ts
export function getApiBase(): string
```

<a id="interface-REASONING_LEVELS"></a>

**`REASONING_LEVELS`** · `src/frontend/lib/backend/config.ts:24` · constant · ×1 files · ×1 uses

```ts
export const REASONING_LEVELS
```

<a id="interface-STORAGE_KEY_GLASS"></a>

**`STORAGE_KEY_GLASS`** · `src/frontend/lib/backend/config.ts:27` · constant · ×1 files · ×1 uses

```ts
export const STORAGE_KEY_GLASS
```

<a id="interface-STORAGE_KEY_NEOVIM"></a>

**`STORAGE_KEY_NEOVIM`** · `src/frontend/lib/backend/config.ts:28` · constant · ×1 files · ×2 uses

```ts
export const STORAGE_KEY_NEOVIM
```

<a id="interface-STORAGE_KEY_THEME"></a>

**`STORAGE_KEY_THEME`** · `src/frontend/lib/backend/config.ts:26` · constant · ×1 files · ×1 uses

```ts
export const STORAGE_KEY_THEME
```
