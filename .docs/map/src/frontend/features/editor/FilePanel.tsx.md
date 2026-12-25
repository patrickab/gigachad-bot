# `src/frontend/features/editor/FilePanel.tsx`

The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content.

Every surface of a tab that wants something beside the chat goes through this one panel: file links in an agent's answer, a session's brainstorm, a PDF chat. The provider holds which content owns the panel, content is rendered into the panel through portals, and pinned tabs stay beside whatever is shown.

Consumes:
- The Neovim setting, which decides whether text files opened one after another share a session
- The device's stored share of the width
- The page layout: the element before the panel must be the tab's main surface, whose width it measures

Provides:
- Opening a file at a line from anywhere under the provider
- One owner at a time: a new owner closes the previous one through its close callback
- Pinned tabs that stay mounted while another tab shows, and whether a given one shows in the open panel, so its content can rest while hidden
- The user-facing messages for files that cannot be loaded

Invariants:
- Panel slot, toggle, panels and the panel's hooks need the provider above them, else they throw
- Collapsing only hides: the slot stays mounted, so Neovim keeps running
- A text file joins the shown file's session only when Neovim is on and both are text; opening another file otherwise starts a new view, opening the shown file again keeps its view

State:
- Owner, pinned tabs, shown tab, shown file and collapse state live in the provider, one per tab
- The dragged width is stored on the device as a share of the width shared with the main surface; an owner that asked for its own width does not change it

Facts:
- Whether a pinned tab shows says nothing about the app tab or the page being hidden
- A hidden tab measures 0 wide: the open width is then taken once the tab is laid out, and an existing width is kept
- The line to show is a new object per open, so opening the shown file at the same line moves the cursor again
- The file view is loaded with the first opened file to keep Neovim, notebooks and viewers out of the start page's bundle
- The owner's header stays in the owner's slot also while a pinned tab shows, so the pinned panel draws a header only without an owner

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/PillTabs.tsx`](../../components/ui/PillTabs.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/navigation/TopBar.tsx`](../navigation/TopBar.tsx.md)
- [`src/frontend/hooks/useRequiredContext.ts`](../../hooks/useRequiredContext.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](../chat/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](RootFileView.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/AgentPanel.tsx`](../factory/AgentPanel.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](../pi/BrowserPanel.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../pi/BtwPanel.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/ThreadPreviewPanel.tsx`](../pi/ThreadPreviewPanel.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/useThreadBrowser.tsx`](../pi/useThreadBrowser.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../pi/useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../pi/useThreadFindings.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)
- [`src/frontend/features/workbench/DocumentChat.tsx`](../workbench/DocumentChat.tsx.md)
- [`src/frontend/features/workbench/FileChat.tsx`](../workbench/FileChat.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FilePanel`](#interface-FilePanel) | function | ×7 | ×18 | Show `children` in the tab's file panel. The header holds the collapse toggle in the panel's top-left corner, then… | `src/frontend/features/editor/FilePanel.tsx:376-405` |
| [`PinnedPanel`](#interface-PinnedPanel) | function | ×7 | ×16 | Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the… | `src/frontend/features/editor/FilePanel.tsx:414-445` |
| [`PanelLauncher`](#interface-PanelLauncher) | function | ×4 | ×4 | Keep a button for pinned tab `id` in the panel's bar while mounted. `onOpen` runs on every click, also while the tab is… | `src/frontend/features/editor/FilePanel.tsx:448-454` |
| [`useOpenFile`](#interface-useOpenFile) | function | ×3 | ×3 | Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim). | `src/frontend/features/editor/FilePanel.tsx:109-111` |
| [`LOAD_MESSAGES`](#interface-LOAD_MESSAGES) | constant | ×2 | ×4 |  | `src/frontend/features/editor/FilePanel.tsx:456-461` |
| [`usePanelTabShown`](#interface-usePanelTabShown) | function | ×2 | ×2 | Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content… | `src/frontend/features/editor/FilePanel.tsx:119-122` |
| [`FilePanelProvider`](#interface-FilePanelProvider) | function | ×1 | ×2 | Own one tab's right file panel, which shares the width with the chat. | `src/frontend/features/editor/FilePanel.tsx:138-222` |
| [`FilePanelSlot`](#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself, placed right after the tab's main surface: the right `SidePanel`. | `src/frontend/features/editor/FilePanel.tsx:232-277` |
| [`FilePanelToggle`](#interface-FilePanelToggle) | function | ×1 | ×1 | Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle. | `src/frontend/features/editor/FilePanel.tsx:280-284` |
| [`useRevealPanelTab`](#interface-useRevealPanelTab) | function | ×1 | ×1 | Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is. | `src/frontend/features/editor/FilePanel.tsx:114-116` |

<a id="interface-FilePanel"></a>

**`FilePanel`** · `src/frontend/features/editor/FilePanel.tsx:376-405` · function · ×7 files · ×18 uses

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
- `bare` keeps only the toggle and `actions`, the toggle then closes through `onClose`, for owners with their own reopen control (PDF chat, workbench chat)

<a id="interface-PinnedPanel"></a>

**`PinnedPanel`** · `src/frontend/features/editor/FilePanel.tsx:414-445` · function · ×7 files · ×16 uses

```tsx
export function PinnedPanel({ id, label, icon, order, isActive = false, onClose, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  order: number
  isActive?: boolean
  onClose?: () => void
  revealKey?: string | null
  children: ReactNode
})
```

Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the same card with only its tab.

- Pinned tabs sort by `order`; with `onClose` the tab has a close button
- Opening a file switches to the file's tab, the pinned tabs stay one click away
- A new non-null `revealKey` (the newest `/btw` question) shows this tab and expands the panel

<a id="interface-PanelLauncher"></a>

**`PanelLauncher`** · `src/frontend/features/editor/FilePanel.tsx:448-454` · function · ×4 files · ×4 uses

```tsx
export function PanelLauncher({ id, label, icon, order, onOpen }: Launcher)
```

Keep a button for pinned tab `id` in the panel's bar while mounted. `onOpen` runs on every click, also while the tab is open; an open tab is shown by the bar itself.

<a id="interface-useOpenFile"></a>

**`useOpenFile`** · `src/frontend/features/editor/FilePanel.tsx:109-111` · function · ×3 files · ×3 uses

```tsx
export function useOpenFile(): (path: string, line?: number) => void
```

Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim).

<a id="interface-LOAD_MESSAGES"></a>

**`LOAD_MESSAGES`** · `src/frontend/features/editor/FilePanel.tsx:456-461` · constant · ×2 files · ×4 uses

```tsx
export const LOAD_MESSAGES: Record<FileLoadFailure, string>
```

<a id="interface-usePanelTabShown"></a>

**`usePanelTabShown`** · `src/frontend/features/editor/FilePanel.tsx:119-122` · function · ×2 files · ×2 uses

```tsx
export function usePanelTabShown(id: string): boolean
```

Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content asks here before it loads.

<a id="interface-FilePanelProvider"></a>

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:138-222` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ children }: { children: ReactNode })
```

Own one tab's right file panel, which shares the width with the chat.

- One `FilePanel` shows at a time, opening another closes the shown one
- Each `PinnedPanel` adds a tab before it, the header then switches between them
- `openFile` shows a file root path, e.g. a file link in a Pi answer. With Neovim a text file opened while one is shown becomes another buffer of its session
- Collapsing hides the panel and keeps its content (Neovim keeps running), opening something expands it

<a id="interface-FilePanelSlot"></a>

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:232-277` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself, placed right after the tab's main surface: the right `SidePanel`.

- Opens at the share of the width the two share last dragged on this device (half at first), never wider than the drag limit
- Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
- The owner's slot comes before the pinned tabs': while a pinned tab shows, only the owner's header stays in it
- Without an owner the header is the slot's own, so a button in it keeps the focus while the tabs change

<a id="interface-FilePanelToggle"></a>

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:280-284` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle.

<a id="interface-useRevealPanelTab"></a>

**`useRevealPanelTab`** · `src/frontend/features/editor/FilePanel.tsx:114-116` · function · ×1 files · ×1 uses

```tsx
export function useRevealPanelTab(): (id: string) => void
```

Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is.
