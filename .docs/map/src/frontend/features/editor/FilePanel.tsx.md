# `src/frontend/features/editor/FilePanel.tsx`

The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content.

Every surface of a tab that wants something beside the chat goes through this one panel, such as file links in an agent's answer or a PDF chat. The provider holds which content owns the panel, content is rendered into it through portals, and pinned tabs stay beside whatever is shown.

Consumes:
- The Neovim setting, which decides whether text files opened one after another share a session
- The device's stored share of the width
- The element before the panel must be the tab's main surface, whose width it measures

Provides:
- Opening a file at a line from anywhere under the provider
- One owner at a time: a new owner closes the previous one through its close callback
- Pinned tabs that stay mounted while another shows, and whether a given one shows
- Launchers: a pinned panel's tab that stays in the header whether or not the panel is open
- The user-facing messages for files that cannot be loaded
- The start of the `open_file` performance record for a newly opened file, cancelled when the file is closed or the panel holding it is collapsed

Invariants:
- The panel's slot, toggle, panels and hooks need the provider above them
- Collapsing only hides: content stays mounted, so Neovim keeps running

State:
- Owner, pinned tabs, launchers, shown tab, shown file and collapse state live in the provider, one per tab
- The dragged width is stored on the device as a share of the width

Facts:
- Hidden or collapsed content goes on loading unless it asks whether it shows
- Collapsing while the panel holds a file cancels any running `open_file`, also one started for a file outside the panel
- The file view is loaded with the first opened file to keep Neovim, notebooks and viewers out of the start page's bundle
- A new object per opened line, so reopening the shown file at the same line moves the cursor again

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](DockedViews.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../factory/AgentPanel.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../factory/TaskView.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](../pi/BrowserPanel.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../pi/BtwPanel.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](../pi/ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/findings/Finding.tsx`](../pi/findings/Finding.tsx.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../pi/useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../pi/useThreadFindings.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](../workbench/WorkbenchChat.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PinnedPanel`](#interface-PinnedPanel) | function | ×8 | ×18 | Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the… | `src/frontend/features/editor/FilePanel.tsx:572-611` |
| [`FilePanel`](#interface-FilePanel) | function | ×7 | ×18 | Show `children` in the tab's file panel. The header holds the collapse toggle in the panel's top-left corner, then… | `src/frontend/features/editor/FilePanel.tsx:529-560` |
| [`useFreePanelFront`](#interface-useFreePanelFront) | function | ×6 | ×7 | Expand the panel and take the front from its pinned tab, for a click that opens something there: a `bare` `FilePanel`,… | `src/frontend/features/editor/FilePanel.tsx:153-155` |
| [`usePanelTabShown`](#interface-usePanelTabShown) | function | ×5 | ×5 | Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content… | `src/frontend/features/editor/FilePanel.tsx:184-187` |
| [`PanelLauncher`](#interface-PanelLauncher) | function | ×4 | ×4 | Keep the tab of pinned panel `id` in the row while mounted. `onOpen` runs on every click, also while the panel is open;… | `src/frontend/features/editor/FilePanel.tsx:614-620` |
| [`useOpenFile`](#interface-useOpenFile) | function | ×4 | ×4 | Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim). | `src/frontend/features/editor/FilePanel.tsx:138-140` |
| [`usePanelView`](#interface-usePanelView) | function | ×4 | ×4 | Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without… | `src/frontend/features/editor/FilePanel.tsx:169-181` |
| [`LOAD_MESSAGES`](#interface-LOAD_MESSAGES) | constant | ×2 | ×4 |  | `src/frontend/features/editor/FilePanel.tsx:622-627` |
| [`FilePanelProvider`](#interface-FilePanelProvider) | function | ×1 | ×2 | Own one tab's right file panel, which shares the width with the chat. | `src/frontend/features/editor/FilePanel.tsx:209-382` |
| [`FilePanelSlot`](#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself, placed right after the tab's main surface: the right `SidePanel`. | `src/frontend/features/editor/FilePanel.tsx:392-437` |
| [`FilePanelToggle`](#interface-FilePanelToggle) | function | ×1 | ×1 | Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle. | `src/frontend/features/editor/FilePanel.tsx:440-444` |
| [`useOpenInWorkbench`](#interface-useOpenInWorkbench) | function | ×1 | ×1 | Open an absolute Markdown or LaTeX path in a workbench tab, undefined where the app offers none. | `src/frontend/features/editor/FilePanel.tsx:143-145` |
| [`useRevealPanelTab`](#interface-useRevealPanelTab) | function | ×1 | ×1 | Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is. A held… | `src/frontend/features/editor/FilePanel.tsx:148-150` |
| [`PanelView`](#interface-PanelView) | interface | ×0 | ×0 |  | `src/frontend/features/editor/FilePanel.tsx:157-166` |

<a id="interface-PinnedPanel"></a>

**`PinnedPanel`** · `src/frontend/features/editor/FilePanel.tsx:572-611` · function · ×8 files · ×18 uses

```tsx
export function PinnedPanel({ id, label, icon, order, isActive = false, onClose, isHeld = false, detach, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  order: number
  isActive?: boolean
  onClose?: () => void
  isHeld?: boolean
  detach?: TabDetach
  revealKey?: string | null
  children: ReactNode
})
```

Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the same card with only its tab.

- Pinned tabs sort by `order`; with `onClose` the tab has a close button
- Opening a file switches to the file's tab, the pinned tabs stay one click away
- A new non-null `revealKey` (the newest `/btw` question) shows this tab and expands the panel
- `isHeld` keeps it in front of what opens by itself, once revealed, picked or pressed. The others also mount again with an old `revealKey`, so a click outside the panel that opens one calls `useFreePanelFront`
- Unmounted while in front it puts back what it covered
- `detach` lets the user take the content out, by the header's button or by dragging the tab

<a id="interface-FilePanel"></a>

**`FilePanel`** · `src/frontend/features/editor/FilePanel.tsx:529-560` · function · ×7 files · ×18 uses

```tsx
export function FilePanel({ label, onClose, actions, width, bare = false, children }: {
  label: string
  onClose: () => void
  actions?: ReactNode
  width?: number
  bare?: boolean
  children: ReactNode
})
```

Show `children` in the tab's file panel. The header holds the collapse toggle in the panel's top-left corner, then `label`, `actions` and a close button.

- `width` px replaces the half-share open width
- `bare` keeps only the toggle and `actions`, the toggle then closes through `onClose`, for owners with their own reopen control (PDF chat, workbench chat). It may open by itself, so a held tab stays in front: a click that opens it calls `useFreePanelFront`
- Beside pinned tabs a `bare` one gets the tab row too, with its `actions` in a row below while it shows

<a id="interface-useFreePanelFront"></a>

**`useFreePanelFront`** · `src/frontend/features/editor/FilePanel.tsx:153-155` · function · ×6 files · ×7 uses

```tsx
export function useFreePanelFront(): () => void
```

Expand the panel and take the front from its pinned tab, for a click that opens something there: a `bare` `FilePanel`, a `PinnedPanel` or `useRevealPanelTab`. What opens by itself must not call it.

<a id="interface-usePanelTabShown"></a>

**`usePanelTabShown`** · `src/frontend/features/editor/FilePanel.tsx:184-187` · function · ×5 files · ×5 uses

```tsx
export function usePanelTabShown(id: string): boolean
```

Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content asks here before it loads.

<a id="interface-PanelLauncher"></a>

**`PanelLauncher`** · `src/frontend/features/editor/FilePanel.tsx:614-620` · function · ×4 files · ×4 uses

```tsx
export function PanelLauncher({ id, label, icon, order, onOpen }: Launcher)
```

Keep the tab of pinned panel `id` in the row while mounted. `onOpen` runs on every click, also while the panel is open; an open one is shown by the row itself.

<a id="interface-useOpenFile"></a>

**`useOpenFile`** · `src/frontend/features/editor/FilePanel.tsx:138-140` · function · ×4 files · ×4 uses

```tsx
export function useOpenFile(): (path: string, line?: number) => void
```

Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim).

<a id="interface-usePanelView"></a>

**`usePanelView`** · `src/frontend/features/editor/FilePanel.tsx:169-181` · function · ×4 files · ×4 uses

```tsx
export function usePanelView(id: string, show: () => void, unmount?: () => void): PanelView
```

Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without `unmount` closing only hides the tab, for one whose content goes on.

<a id="interface-LOAD_MESSAGES"></a>

**`LOAD_MESSAGES`** · `src/frontend/features/editor/FilePanel.tsx:622-627` · constant · ×2 files · ×4 uses

```tsx
export const LOAD_MESSAGES: Record<FileLoadFailure, string>
```

<a id="interface-FilePanelProvider"></a>

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:209-382` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ onOpenInWorkbench, children }: { onOpenInWorkbench?: (path: string) => void; children: ReactNode })
```

Own one tab's right file panel, which shares the width with the chat.

- One `FilePanel` shows at a time, opening another closes the shown one
- Each `PinnedPanel` adds a tab before it, the header then switches between them
- `openFile` shows a file root path, e.g. a file link in a Pi answer. With Neovim a text file opened while one is shown becomes another buffer of its session
- Collapsing hides the panel and keeps its content (Neovim keeps running), opening something expands it

<a id="interface-FilePanelSlot"></a>

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:392-437` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself, placed right after the tab's main surface: the right `SidePanel`.

- Opens at the share of the width the two share last dragged on this device (half at first), never wider than the drag limit
- Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
- The owner's slot comes before the pinned tabs': while a pinned tab shows, only the owner's header stays in it
- Without an owner the header is the slot's own, so a button in it keeps the focus while the tabs change

<a id="interface-FilePanelToggle"></a>

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:440-444` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle.

<a id="interface-useOpenInWorkbench"></a>

**`useOpenInWorkbench`** · `src/frontend/features/editor/FilePanel.tsx:143-145` · function · ×1 files · ×1 uses

```tsx
export function useOpenInWorkbench(): ((path: string) => void) | undefined
```

Open an absolute Markdown or LaTeX path in a workbench tab, undefined where the app offers none.

<a id="interface-useRevealPanelTab"></a>

**`useRevealPanelTab`** · `src/frontend/features/editor/FilePanel.tsx:148-150` · function · ×1 files · ×1 uses

```tsx
export function useRevealPanelTab(): (id: string) => void
```

Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is. A held tab keeps the front: a click calls `useFreePanelFront` first.

<a id="interface-PanelView"></a>

**`PanelView`** · `src/frontend/features/editor/FilePanel.tsx:157-166` · interface · ×0 files · ×0 uses

```tsx
export interface PanelView
```
