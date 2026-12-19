# `src/frontend/lib/platform/index.ts`

The frontend's one platform seam: the browser or the Tauri desktop app, resolved once at module load.

## Directory

- [`src/frontend/lib/platform/`](../platform.md)

## Imports

- [`src/frontend/lib/platform/browser.ts`](browser.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md)

## Imported by

- [`src/frontend/app/_components/AppEntry.tsx`](../../app/_components/AppEntry.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](../../features/navigation/useWorkspaceDocuments.ts.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../../features/notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/settings/ServerAddress.tsx`](../../features/settings/ServerAddress.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/lib/backend/config.ts`](../backend/config.ts.md)
- [`src/frontend/lib/platform/browser.ts`](browser.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](desktop.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`platform`](#interface-platform) | constant | ×9 | ×13 |  | `src/frontend/lib/platform/index.ts:34` |
| [`Platform`](#interface-Platform) | interface | ×2 | ×2 |  | `src/frontend/lib/platform/index.ts:13-27` |
| [`PlatformFeature`](#interface-PlatformFeature) | type | ×0 | ×0 | Features that need a desktop-class client; the backend's own checks (host access, Neovim installed) still apply on top. | `src/frontend/lib/platform/index.ts:11` |
| [`PlatformKind`](#interface-PlatformKind) | type | ×0 | ×0 |  | `src/frontend/lib/platform/index.ts:9` |

<a id="interface-platform"></a>

**`platform`** · `src/frontend/lib/platform/index.ts:34` · constant · ×9 files · ×13 uses

```ts
export const platform: Platform
```

<a id="interface-Platform"></a>

**`Platform`** · `src/frontend/lib/platform/index.ts:13-27` · interface · ×2 files · ×2 uses

```ts
export interface Platform
```

<a id="interface-PlatformFeature"></a>

**`PlatformFeature`** · `src/frontend/lib/platform/index.ts:11` · type · ×0 files · ×0 uses

```ts
export type PlatformFeature
```

Features that need a desktop-class client; the backend's own checks (host access, Neovim installed) still apply on top.

<a id="interface-PlatformKind"></a>

**`PlatformKind`** · `src/frontend/lib/platform/index.ts:9` · type · ×0 files · ×0 uses

```ts
export type PlatformKind
```
