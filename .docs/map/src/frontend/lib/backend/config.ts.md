# `src/frontend/lib/backend/config.ts`

The backend's address for every HTTP, SSE and WebSocket client (`getApiBase()`, read at call time), plus app-wide…

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/platform/index.ts`](../platform/index.ts.md)

## Imported by

- [`src/frontend/app/layout.tsx`](../../app/layout.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/notebook/serviceManager.ts`](../../features/notebook/serviceManager.ts.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/hooks/useGlassMode.ts`](../../hooks/useGlassMode.ts.md)
- [`src/frontend/lib/backend/api/http.ts`](api/http.ts.md)
- [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md)
- [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md)
- [`src/frontend/lib/backend/syncStream.ts`](syncStream.ts.md)
- [`src/frontend/lib/backend/urls.ts`](urls.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`getApiBase`](#interface-getApiBase) | function | ×6 | ×14 |  | `src/frontend/lib/backend/config.ts:33-38` |
| [`LOCAL_BACKEND_API_BASE`](#interface-LOCAL_BACKEND_API_BASE) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:12` |
| [`LOOPBACK_HOSTNAMES`](#interface-LOOPBACK_HOSTNAMES) | constant | ×1 | ×1 | Page hostnames on which the browser talks to the local dev backend directly. | `src/frontend/lib/backend/config.ts:11` |
| [`REASONING_LEVELS`](#interface-REASONING_LEVELS) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:40` |
| [`STORAGE_KEY_GLASS`](#interface-STORAGE_KEY_GLASS) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:43` |
| [`STORAGE_KEY_NEOVIM`](#interface-STORAGE_KEY_NEOVIM) | constant | ×1 | ×2 |  | `src/frontend/lib/backend/config.ts:44` |
| [`STORAGE_KEY_THEME`](#interface-STORAGE_KEY_THEME) | constant | ×1 | ×1 |  | `src/frontend/lib/backend/config.ts:42` |

<a id="interface-getApiBase"></a>

**`getApiBase`** · `src/frontend/lib/backend/config.ts:33-38` · function · ×6 files · ×14 uses

```ts
export function getApiBase(): string
```

<a id="interface-LOCAL_BACKEND_API_BASE"></a>

**`LOCAL_BACKEND_API_BASE`** · `src/frontend/lib/backend/config.ts:12` · constant · ×1 files · ×1 uses

```ts
export const LOCAL_BACKEND_API_BASE
```

<a id="interface-LOOPBACK_HOSTNAMES"></a>

**`LOOPBACK_HOSTNAMES`** · `src/frontend/lib/backend/config.ts:11` · constant · ×1 files · ×1 uses

```ts
export const LOOPBACK_HOSTNAMES
```

Page hostnames on which the browser talks to the local dev backend directly.

<a id="interface-REASONING_LEVELS"></a>

**`REASONING_LEVELS`** · `src/frontend/lib/backend/config.ts:40` · constant · ×1 files · ×1 uses

```ts
export const REASONING_LEVELS
```

<a id="interface-STORAGE_KEY_GLASS"></a>

**`STORAGE_KEY_GLASS`** · `src/frontend/lib/backend/config.ts:43` · constant · ×1 files · ×1 uses

```ts
export const STORAGE_KEY_GLASS
```

<a id="interface-STORAGE_KEY_NEOVIM"></a>

**`STORAGE_KEY_NEOVIM`** · `src/frontend/lib/backend/config.ts:44` · constant · ×1 files · ×2 uses

```ts
export const STORAGE_KEY_NEOVIM
```

<a id="interface-STORAGE_KEY_THEME"></a>

**`STORAGE_KEY_THEME`** · `src/frontend/lib/backend/config.ts:42` · constant · ×1 files · ×1 uses

```ts
export const STORAGE_KEY_THEME
```
