# `src/frontend/app/_components/TabContent.tsx`

One tab's content: its chat, or the workspace item it shows (canvas, document, Pi thread, workbench, factory) beside it.

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](useTabChat.ts.md)
- [`src/frontend/components/ui/ContentArea.tsx`](../../components/ui/ContentArea.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/SaveAsModal.tsx`](../../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](../../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../../features/chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/DocumentPicker.tsx`](../../features/editor/DocumentPicker.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/LazyDocumentEditor.ts`](../../features/editor/LazyDocumentEditor.ts.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/canvas/useCanvasView.ts`](../../features/editor/canvas/useCanvasView.ts.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../features/navigation/TopBarSlots.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](../../features/pi/MemoryTool.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/useSkillCommands.ts`](../../features/pi/useSkillCommands.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabContent`](#interface-TabContent) | constant | ×1 | ×1 | One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts. Memoized on this… | `src/frontend/app/_components/TabContent.tsx:66-68` |
| [`TabChat`](#interface-TabChat) | function | ×0 | ×0 | The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it. | `src/frontend/app/_components/TabContent.tsx:71-75` |
| [`measureSidebarInsets`](#interface-measureSidebarInsets) | function | ×0 | ×0 | Keep `--under-left` and `--under-right` on the tab's main area: the px between it and the app's left edge (the… | `src/frontend/app/_components/TabContent.tsx:48-60` |

<a id="interface-TabContent"></a>

**`TabContent`** · `src/frontend/app/_components/TabContent.tsx:66-68` · constant · ×1 files · ×1 uses

```tsx
export const TabContent
```

One tab's workspace: the chat (or canvas) with its top bar, file panel and keyboard shortcuts.
Memoized on this hook-free wrapper (see `AppSidebar`), so a tab switch or a history refresh re-renders only the tabs whose context changed.

<a id="interface-TabChat"></a>

**`TabChat`** · `src/frontend/app/_components/TabContent.tsx:71-75` · function · ×0 files · ×0 uses

```tsx
export function TabChat({ chat, ...props }: { chat: ChatStore } & Omit<ChatContainerProps, "messages" | "isStreaming" | "onCancel">)
```

The tab's chat on its store: the only subscriber of the messages, so a token frame renders nothing above it.

<a id="interface-measureSidebarInsets"></a>

**`measureSidebarInsets`** · `src/frontend/app/_components/TabContent.tsx:48-60` · function · ×0 files · ×0 uses

```tsx
export function measureSidebarInsets(main: HTMLElement): (() => void) | undefined
```

Keep `--under-left` and `--under-right` on the tab's main area: the px between it and the app's left edge (the sidebar's share with its gutter, left of the tab stack)
and between it and the tab's right edge (the file panel's). A surface running under the sidebars (`runsUnderSidebars`) extends its body by them, the cards float over it.
