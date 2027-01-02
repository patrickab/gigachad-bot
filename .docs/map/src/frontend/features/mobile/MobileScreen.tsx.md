# `src/frontend/features/mobile/MobileScreen.tsx`

The frame of the phone's screens: header with back link and title, scrolling body and bottom navigation

Consumes:
- The data layer, which `MobileClient.tsx` configures
- The user settings and backend config loads at app start
- Whether the backend config denies this login host access

Provides:
- Back returns to the phone screen before this one, else to the screen one level up
- The bottom navigation between the root lists on screens without a back link
- For a login without host access the navigation offers no Factory link, and its Workbench link goes to the canvases

Invariants:
- No `SettingsProvider` runs under `/m`, so this frame loads the user settings itself, and the backend config, without which the thread socket does not open
- Touch targets of the header and navigation are at least 44 px

Facts:
- The full navigation shows until the backend config answers that host access is denied
- A tap on the navigation's Factory link from another screen starts the `open_board` timing, which the factory home ends

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/components/ui/ConnectionStatus.tsx`](../../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/mobile/routes.ts`](routes.ts.md)
- [`src/frontend/features/mobile/screenTrail.ts`](screenTrail.ts.md)
- [`src/frontend/features/mobile/ui.tsx`](ui.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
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
| [`MobileScreen`](#interface-MobileScreen) | function | ×18 | ×44 |  | `src/frontend/features/mobile/MobileScreen.tsx:42-86` |

<a id="interface-MobileScreen"></a>

**`MobileScreen`** · `src/frontend/features/mobile/MobileScreen.tsx:42-86` · function · ×18 files · ×44 uses

```tsx
export function MobileScreen({ title, subtitle, onTitle, back, actions, children }: MobileScreenProps)
```
