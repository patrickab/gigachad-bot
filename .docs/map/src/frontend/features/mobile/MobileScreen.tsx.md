# `src/frontend/features/mobile/MobileScreen.tsx`

The frame of the phone's screens: header with back link, title and connection state, scrolling body, bottom navigation.

Consumes:
- The data layer's aggregate connection state
- The browser platform the data layer needs before its first request
- The user's settings load, which no settings provider starts under `/m`

Provides:
- Configures the shared data layer for the phone UI when its module loads, then turns performance recording on
- Loads the user's settings with the first screen of an app start; a failed load leaves the cached ones
- The bottom navigation between the root lists on screens without a back link

Invariants:
- A phone page that makes requests must render this frame, or the data layer is not configured before them; the `/m` entry page only redirects and does without
- Touch targets are at least 44 px

Facts:
- The data layer setup is an import side effect; making it lazy or moving it into an effect lets requests run first
- A tap on the nav's Factory link from another screen starts `open_board`, which the factory home ends

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/components/ui/ConnectionStatus.tsx`](../../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](routes.ts.md)
- [`src/frontend/features/mobile/screenTrail.ts`](screenTrail.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../../lib/clientSetup.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/m/canvases/page.tsx`](../../app/m/canvases/page.tsx.md)
- [`src/frontend/app/m/chat/page.tsx`](../../app/m/chat/page.tsx.md)
- [`src/frontend/app/m/document/page.tsx`](../../app/m/document/page.tsx.md)
- [`src/frontend/app/m/file/page.tsx`](../../app/m/file/page.tsx.md)
- [`src/frontend/app/m/task/page.tsx`](../../app/m/task/page.tsx.md)
- [`src/frontend/app/m/thread/page.tsx`](../../app/m/thread/page.tsx.md)
- [`src/frontend/app/m/wave/page.tsx`](../../app/m/wave/page.tsx.md)
- [`src/frontend/app/m/workbench/page.tsx`](../../app/m/workbench/page.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MobileScreen`](#interface-MobileScreen) | function | ×18 | ×44 | One phone page: header, a self-scrolling body, and the channel nav when it has no back link. | `src/frontend/features/mobile/MobileScreen.tsx:55-99` |

<a id="interface-MobileScreen"></a>

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:55-99` · function · ×18 files · ×44 uses

```tsx
export function MobileScreen({ title, subtitle, onTitle, back, actions, children }: MobileScreenProps)
```

One phone page: header, a self-scrolling body, and the channel nav when it has no back link.
