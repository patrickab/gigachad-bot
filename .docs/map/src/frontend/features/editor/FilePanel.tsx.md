# `src/frontend/features/editor/FilePanel.tsx`

The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content.

Content that a tab wants beside the chat, such as a file opened from an agent's answer or a PDF chat, goes into this one panel. The provider holds which content owns the panel, content is rendered into it through portals, and pinned tabs stay in its tab row beside the owner.

Consumes:
- The Neovim setting, which decides whether text files opened one after another share a session
- The app's file rename and removal events
- The device's stored share of the width
- The panel's parent element, whose width it measures; the element before the panel must be the tab's main surface, which shares that width
- The shared center stores: the width the main surface needs and whether the left sidebar is beside; the active tab's panel publishes there how it stands
- The center card's width and look, so that a centered tab covering the main surface is sized and follows the center like a center card

Provides:
- Opening a file at a line from anywhere under the provider
- The opened file is followed through renames and closed when it or a folder around it is deleted; a Neovim session first saves its other files
- One owner at a time: a new owner closes the previous one through its close callback
- Pinned tabs that stay mounted while another shows, and whether a given one shows
- Leaving or closing a pinned tab that is in front puts back what it covered, another tab or a shut panel
- A centered pinned tab takes the main surface's place while it shows, until the user pulls it off
- Launchers: a tab that stays in the panel's tab row whether or not its pinned panel is there
- The user-facing messages for files that cannot be loaded
- The start of the `open_file` performance record for a newly opened file, cancelled when the file is closed or the panel is shut by its toggle
- One fixed order of the tab row by each tab's place; a new pinned tab needs a place in it
- What the user opens comes to the front; what the app opens does too, except over a held tab such as a docked canvas

Invariants:
- The panel's slot, toggle, panels and hooks need the provider above them
- Collapsing only hides: content stays mounted, so Neovim keeps running

State:
- Owner, pinned tabs, launchers, shown tab, what each tab covered, shown file and collapse state live in the provider, one per tab
- The dragged width is stored on the device as a share of the width

Facts:
- Hidden or collapsed content goes on loading unless it asks whether it shows
- Opening a file that cannot join the shown file's Neovim session first saves the open document; if that fails, the shown file stays
- Images, PDFs, Markdown, notebooks, canvases and `.plot.json` files never share a Neovim session
- Shutting the panel by its toggle while it holds a file cancels any running `open_file`, also one started for a file outside the panel
- A centered tab closed for good while it shuts the panel is unmounted only once the panel is shut, so the panel does not slide away emptied
- A centered tab covering the main surface takes the center card's width, not the shared width; the side panel must report its arrival to that width hook, which until then adds the center's expected growth from the easing left sidebar
- The file view is loaded with the first opened file to keep Neovim, notebooks and viewers out of the start page's bundle
- A new object per opened line, so reopening the shown file at the same line moves the cursor again

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/CenterCard.tsx`](../../components/ui/CenterCard.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/components/ui/center.ts`](../../components/ui/center.ts.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](openDocuments.ts.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../hooks/useOutgoing.ts.md)
- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](DockedViews.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](FileViewer.tsx.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../factory/AgentPanel.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../factory/TaskView.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](../pi/BrowserPanel.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../pi/BtwPanel.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](../pi/ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../pi/frontThread.ts.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/DocumentFrame.tsx`](../workbench/DocumentFrame.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PinnedPanel`](#interface-PinnedPanel) | function | ×7 | ×16 | Keep `children` in the tab's file panel as pinned tab `id`; with `onClose` the tab has a close button. | `src/frontend/features/editor/FilePanel.tsx:695-734` |
| [`FilePanel`](#interface-FilePanel) | function | ×6 | ×20 | Show `children` as the owner of the tab's file panel, closing the previous owner. `width` px replaces the width the… | `src/frontend/features/editor/FilePanel.tsx:654-686` |
| [`LOAD_MESSAGES`](#interface-LOAD_MESSAGES) | constant | ×4 | ×5 |  | `src/frontend/features/editor/FilePanel.tsx:745-750` |
| [`useOpenFile`](#interface-useOpenFile) | function | ×4 | ×4 | Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim). | `src/frontend/features/editor/FilePanel.tsx:159-161` |
| [`usePanelTabShown`](#interface-usePanelTabShown) | function | ×4 | ×4 | Whether pinned tab `id` is in front and the panel is not collapsed. It knows nothing of a hidden app tab or page. | `src/frontend/features/editor/FilePanel.tsx:221-224` |
| [`usePanelView`](#interface-usePanelView) | function | ×4 | ×5 | Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without… | `src/frontend/features/editor/FilePanel.tsx:207-218` |
| [`useRevealPanelTab`](#interface-useRevealPanelTab) | function | ×4 | ×4 | Show a pinned tab by its id, expanding the panel; one not pinned yet shows once it is. | `src/frontend/features/editor/FilePanel.tsx:169-171` |
| [`CHAT_PANEL_WIDTH_PX`](#interface-CHAT_PANEL_WIDTH_PX) | constant | ×2 | ×3 |  | `src/frontend/features/editor/FilePanel.tsx:37` |
| [`PanelLauncher`](#interface-PanelLauncher) | function | ×2 | ×2 | Keep the tab of pinned panel `id` in the row while mounted, whether or not that panel is there. `onOpen` runs on every… | `src/frontend/features/editor/FilePanel.tsx:737-743` |
| [`useBarePanel`](#interface-useBarePanel) | function | ×2 | ×3 | Whether a `bare` `FilePanel` is open, and its setter for the user: opening also brings an open but covered one to the… | `src/frontend/features/editor/FilePanel.tsx:184-193` |
| [`FilePanelProvider`](#interface-FilePanelProvider) | function | ×1 | ×2 | Holds the file panel of one app tab and the file opened in it, which it follows through renames and closes when… | `src/frontend/features/editor/FilePanel.tsx:238-468` |
| [`FilePanelSlot`](#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself. It must directly follow the tab's main surface, whose width it shares. | `src/frontend/features/editor/FilePanel.tsx:476-578` |
| [`FilePanelToggle`](#interface-FilePanelToggle) | function | ×1 | ×1 | Opens the collapsed or empty file panel; not there while the panel shows, which has its own toggle. | `src/frontend/features/editor/FilePanel.tsx:581-585` |
| [`PanelOpener`](#interface-PanelOpener) | type | ×1 | ×1 | Who opens something in the panel. What the user opens comes to the front; what the app opens does too, except over a… | `src/frontend/features/editor/FilePanel.tsx:48` |
| [`useOpenInWorkbench`](#interface-useOpenInWorkbench) | function | ×1 | ×2 | Open an absolute Markdown or LaTeX path in a workbench tab, undefined where the app offers none. | `src/frontend/features/editor/FilePanel.tsx:164-166` |
| [`useOwnerPanel`](#interface-useOwnerPanel) | function | ×1 | ×1 | What the tab itself opens in its panel: whether that is in front there and not collapsed, and `open`, which brings it… | `src/frontend/features/editor/FilePanel.tsx:174-181` |
| [`PanelView`](#interface-PanelView) | interface | ×0 | ×0 |  | `src/frontend/features/editor/FilePanel.tsx:195-204` |

<a id="interface-PinnedPanel"></a>

**`PinnedPanel`** · `src/frontend/features/editor/FilePanel.tsx:695-734` · function · ×7 files · ×16 uses

```tsx
export function PinnedPanel({ id, label, icon, place, isActive = false, onClose, isHeld = false, isCentered = false, detach, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  place: TabPlace
  isActive?: boolean
  onClose?: () => void
  isHeld?: boolean
  isCentered?: boolean
  detach?: TabDetach
  revealKey?: string | null
  children: ReactNode
})
```

Keep `children` in the tab's file panel as pinned tab `id`; with `onClose` the tab has a close button.

- A new non-null `revealKey` reveals it as opened by the app, see `PanelOpener`. For the user: `usePanelView` or `useRevealPanelTab`
- `isHeld`: the app opens nothing over it once it was revealed, picked or pressed
- `isCentered`: it takes the main surface's place while it shows, until the user pulls it off

<a id="interface-FilePanel"></a>

**`FilePanel`** · `src/frontend/features/editor/FilePanel.tsx:654-686` · function · ×6 files · ×20 uses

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

Show `children` as the owner of the tab's file panel, closing the previous owner. `width` px replaces the width the user dragged last.

`bare` is for owners with their own reopen control, which hold their state in `useBarePanel`: the header has no label, and its toggle closes them.

<a id="interface-LOAD_MESSAGES"></a>

**`LOAD_MESSAGES`** · `src/frontend/features/editor/FilePanel.tsx:745-750` · constant · ×4 files · ×5 uses

```tsx
export const LOAD_MESSAGES: Record<FileLoadFailure, string>
```

<a id="interface-useOpenFile"></a>

**`useOpenFile`** · `src/frontend/features/editor/FilePanel.tsx:159-161` · function · ×4 files · ×4 uses

```tsx
export function useOpenFile(): (path: string, line?: number) => void
```

Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim).

<a id="interface-usePanelTabShown"></a>

**`usePanelTabShown`** · `src/frontend/features/editor/FilePanel.tsx:221-224` · function · ×4 files · ×4 uses

```tsx
export function usePanelTabShown(id: string): boolean
```

Whether pinned tab `id` is in front and the panel is not collapsed. It knows nothing of a hidden app tab or page.

<a id="interface-usePanelView"></a>

**`usePanelView`** · `src/frontend/features/editor/FilePanel.tsx:207-218` · function · ×4 files · ×5 uses

```tsx
export function usePanelView(id: string, show: () => void, unmount?: () => void): PanelView
```

Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without `unmount` closing only hides the tab, for one whose content goes on.

<a id="interface-useRevealPanelTab"></a>

**`useRevealPanelTab`** · `src/frontend/features/editor/FilePanel.tsx:169-171` · function · ×4 files · ×4 uses

```tsx
export function useRevealPanelTab(): (id: string, openedBy: PanelOpener) => void
```

Show a pinned tab by its id, expanding the panel; one not pinned yet shows once it is.

<a id="interface-CHAT_PANEL_WIDTH_PX"></a>

**`CHAT_PANEL_WIDTH_PX`** · `src/frontend/features/editor/FilePanel.tsx:37` · constant · ×2 files · ×3 uses

```tsx
export const CHAT_PANEL_WIDTH_PX
```

<a id="interface-PanelLauncher"></a>

**`PanelLauncher`** · `src/frontend/features/editor/FilePanel.tsx:737-743` · function · ×2 files · ×2 uses

```tsx
export function PanelLauncher({ id, label, icon, place, onOpen }: Launcher)
```

Keep the tab of pinned panel `id` in the row while mounted, whether or not that panel is there. `onOpen` runs on every click, also while it is.

<a id="interface-useBarePanel"></a>

**`useBarePanel`** · `src/frontend/features/editor/FilePanel.tsx:184-193` · function · ×2 files · ×3 uses

```tsx
export function useBarePanel(isOpenFromStart: boolean): [isOpen: boolean, setOpenByUser: (isOpen: boolean) => Opening]
```

Whether a `bare` `FilePanel` is open, and its setter for the user: opening also brings an open but covered one to the front. One open from the start was opened by the app.

<a id="interface-FilePanelProvider"></a>

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:238-468` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ onOpenInWorkbench, children }: { onOpenInWorkbench?: (path: string) => void; children: ReactNode })
```

Holds the file panel of one app tab and the file opened in it, which it follows through renames and closes when deleted. `onOpenInWorkbench` opens a file in the workbench of a tab of its own.

<a id="interface-FilePanelSlot"></a>

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:476-578` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself. It must directly follow the tab's main surface, whose width it shares.

<a id="interface-FilePanelToggle"></a>

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:581-585` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Opens the collapsed or empty file panel; not there while the panel shows, which has its own toggle.

<a id="interface-PanelOpener"></a>

**`PanelOpener`** · `src/frontend/features/editor/FilePanel.tsx:48` · type · ×1 files · ×1 uses

```tsx
export type PanelOpener
```

Who opens something in the panel. What the user opens comes to the front; what the app opens does too, except over a held tab (a docked canvas).

<a id="interface-useOpenInWorkbench"></a>

**`useOpenInWorkbench`** · `src/frontend/features/editor/FilePanel.tsx:164-166` · function · ×1 files · ×2 uses

```tsx
export function useOpenInWorkbench(): ((path: string) => void) | undefined
```

Open an absolute Markdown or LaTeX path in a workbench tab, undefined where the app offers none.

<a id="interface-useOwnerPanel"></a>

**`useOwnerPanel`** · `src/frontend/features/editor/FilePanel.tsx:174-181` · function · ×1 files · ×1 uses

```tsx
export function useOwnerPanel(): { isShown: boolean; open: (show: () => void) => Opening }
```

What the tab itself opens in its panel: whether that is in front there and not collapsed, and `open`, which brings it there by `show` without losing text of a file in its place, and answers whether it came.

<a id="interface-PanelView"></a>

**`PanelView`** · `src/frontend/features/editor/FilePanel.tsx:195-204` · interface · ×0 files · ×0 uses

```tsx
export interface PanelView
```
