// What a thread's agent shows the user, each a row in the transcript and a tab of the file panel: widgets (tool `show_widget`,
// HTML pages kept with the thread) and files of its working directory (tool `show_preview`)
// - A file part is `{title, file}`; its tab reads the file itself and follows it on disk
// - A version is a UI-only part `{widget, title, html}`; a tab always shows the newest one, so an edit updates an open tab
// - A new version opens and comes to the front by itself only when it arrives live in the thread the user is looking at;
//   loaded ones and those of a background tab wait for a click on their row. A canvas over the panel stays there until that click
// - A plot (tool `show_plot`) is drawn in the transcript itself (`ThreadPlot.tsx`)
// - A zettelkasten note (tool `zettelkasten_write`) is a row too, `{name, title}`, that opens the zettelkasten instead of a tab
// - A script error of an open widget goes to the backend, which hands it to the agent with the next message; its row says so
// - Untrusted pages: framed by `HtmlFrame`, and as a browser tab of their own served in a sandbox (`threadWidgetPageUrl`)
// - `PiTab.tsx` wraps its thread in `ThreadWidgets`; a transcript outside it shows the rows without the button.
//   Importing this module registers the row
"use client"

import dynamic from "next/dynamic"
import { createContext, useCallback, useContext, useEffect, useEffectEvent, useMemo, useState, type ReactNode } from "react"
import { ExternalLink, FileText, LibraryBig, PanelsTopLeft, TriangleAlert, type LucideIcon } from "lucide-react"
import { useTabActive } from "@/contexts/TabContext"
import { HtmlFrame } from "@/components/content/HtmlFrame"
import { PinnedPanel, useRevealPanelTab, useFreePanelFront } from "@/features/editor/FilePanel"
import { registerUiPartRenderer } from "@/features/threads/renderers"
import { useThreadSelector } from "@/features/threads/useThread"
import { liveThread, reportWidgetError, threadWidgetPageUrl, type LiveThreadState } from "@/lib/client"
import { LibraryCard } from "@/components/ui/Library"
import { openSnapView } from "@/components/ui/snap-view/defineSnapView"
import { useDetachDrag } from "@/components/ui/snap-view/detachDrag"
import type { SnapRect } from "@/components/ui/snap-view/openViews"
import { fileView } from "@/features/editor/snapViews"
import { VisualOutputs } from "@/components/content/VisualActions"
import { ThreadPlot } from "./ThreadPlot"
import { openZettelkastenNote } from "@/features/zettelkasten/snapZettelkastenView"
import { filePreviewOf, newestWidgets, PLOT_UI_PART_TOOL, plotTitleOf, PREVIEW_UI_PART_TOOL, shownFiles, WIDGET_ERROR_UI_PART_TOOL, WIDGET_UI_PART_TOOL, widgetErrorOf, widgetOf, writtenNoteOf, ZETTELKASTEN_UI_PART_TOOL, type UiPart } from "@/lib/domain/threads"

// Loaded with the first file shown: Neovim and the notebook sync stay out of the start page's bundle.
const LazyFilePreview = dynamic(
  () => import("@/features/editor/RootFileView").then((m) => ({ default: m.FilePreview })),
  { ssr: false },
)

/** The panel's pinned tabs after the preview (3). */
const WIDGET_TAB_ORDER = 4
const ROW_ACTION_CLASS = "rounded p-0.5 text-ink-subtle hover:text-ink"

interface WidgetActions {
  threadId: string
  /** Open a shown widget or file by its tab id. */
  open: (tab: string) => void
}

const WidgetContext = createContext<WidgetActions | null>(null)

const widgetTab = (widget: string) => `widget-${widget}`
const fileTab = (file: string) => `shown-file-${file}`
const selectUiParts = (state: LiveThreadState) => state.thread.uiParts

/** The tab a part belongs to, null for a part that shows nothing in the panel. */
function tabOf(part: UiPart): string | null {
  const widget = part.tool === WIDGET_UI_PART_TOOL ? widgetOf(part.content) : null
  if (widget) return widgetTab(widget.widget)
  const preview = part.tool === PREVIEW_UI_PART_TOOL ? filePreviewOf(part.content) : null
  return preview && fileTab(preview.file)
}

/** Call `onArrived` with the tab of each widget version or file that arrives in the loaded thread after mounting. */
function useArrivingTabs(threadId: string, onArrived: (tab: string) => void): void {
  const arrived = useEffectEvent(onArrived)
  useEffect(() => {
    const { store } = liveThread(threadId)
    // Parts are read apart from the thread's items, so "loaded" alone does not tell an old part from a new one: its time does
    const mountedAt = Date.now()
    const handled = new Set<string>()
    const checkParts = () => {
      for (const part of selectUiParts(store.get())) {
        const tab = handled.has(part.callId) ? null : tabOf(part)
        if (tab === null) continue
        handled.add(part.callId)
        if (Date.parse(part.at) > mountedAt) arrived(tab)
      }
    }
    checkParts()
    return store.subscribe(checkParts)
  }, [threadId])
}

/** `children` (the thread's view) with its widgets: `panel` tabs for the opened ones, and what the rows open them with. */
export function ThreadWidgets({ threadId, children }: { threadId: string; children: ReactNode }) {
  const parts = useThreadSelector(threadId, selectUiParts)
  const widgets = useMemo(() => newestWidgets(parts), [parts])
  const files = useMemo(() => shownFiles(parts), [parts])
  const [openTabs, setOpenTabs] = useState<readonly string[]>([])
  const isActive = useTabActive()
  const revealTab = useRevealPanelTab()
  const freePanelFront = useFreePanelFront()

  const open = useCallback((tab: string) => {
    setOpenTabs((tabs) => (tabs.includes(tab) ? tabs : [...tabs, tab]))
    revealTab(tab)
  }, [revealTab])
  // Losing a report only costs the agent the hint, the user sees the broken page either way
  const reportError = (widget: string, message: string) => void reportWidgetError(threadId, widget, message).catch(() => {})
  const close = (closed: string) => setOpenTabs((tabs) => tabs.filter((tab) => tab !== closed))
  useArrivingTabs(threadId, (tab) => {
    if (isActive && document.visibilityState === "visible") open(tab)
  })

  const actions = useMemo(() => ({ threadId, open: (tab: string) => { freePanelFront(); open(tab) } }), [threadId, open, freePanelFront])
  return (
    <WidgetContext.Provider value={actions}>
      <VisualOutputs>{children}</VisualOutputs>
      {[...widgets.values()].filter((widget) => openTabs.includes(widgetTab(widget.widget))).map(({ widget, title, html }) => (
        <PinnedPanel key={widget} id={widgetTab(widget)} label={title} icon={PanelsTopLeft} order={WIDGET_TAB_ORDER} onClose={() => close(widgetTab(widget))}>
          <HtmlFrame html={html} title={title} isFilling onScriptError={(message) => reportError(widget, message)} />
        </PinnedPanel>
      ))}
      {files.filter(({ file }) => openTabs.includes(fileTab(file))).map(({ file, title }) => (
        <FileTab key={file} file={file} title={title} onClose={() => close(fileTab(file))} />
      ))}
    </WidgetContext.Provider>
  )
}

/** A file the agent showed, as a tab that can be taken out into a window. */
function FileTab({ file, title, onClose }: { file: string; title: string; onClose: () => void }) {
  const float = (rect?: SnapRect) => {
    onClose()
    return openSnapView(fileView, { path: file, projectSlug: null, title }, rect)
  }
  const drag = useDetachDrag({ subject: file }, float)
  return (
    <PinnedPanel id={fileTab(file)} label={title} icon={FileText} order={WIDGET_TAB_ORDER} onClose={onClose} detach={{ label: "Float file", onClick: () => float(), onPress: drag }}>
      <LazyFilePreview path={file} title={title} />
    </PinnedPanel>
  )
}

/** The row of something the agent showed; `pageUrl` also offers it as a browser tab of its own. */
function ShownRow({ onOpen, title, icon: Icon, pageUrl }: { onOpen: (actions: WidgetActions) => void; title: string; icon: LucideIcon; pageUrl?: (threadId: string) => string }) {
  const actions = useContext(WidgetContext)
  return (
    <div className="my-1 flex items-center gap-1 text-xs text-ink-muted">
      <button
        type="button"
        disabled={!actions}
        onClick={() => actions && onOpen(actions)}
        className="flex min-w-0 items-center gap-1.5 rounded px-1 py-0.5 text-left hover:text-ink disabled:hover:text-ink-muted"
      >
        <Icon size={12} aria-hidden="true" className="shrink-0" />
        <span className="truncate">{title}</span>
      </button>
      {actions && pageUrl && (
        <a
          href={pageUrl(actions.threadId)}
          target="_blank"
          rel="noreferrer"
          aria-label={`Open ${title} in a new browser tab`}
          className={ROW_ACTION_CLASS}
        >
          <ExternalLink size={12} aria-hidden="true" />
        </a>
      )}
    </div>
  )
}

registerUiPartRenderer(WIDGET_UI_PART_TOOL, (part, next) => {
  const widget = widgetOf(part.content)
  if (!widget) return next()
  return <ShownRow onOpen={({ open }) => open(widgetTab(widget.widget))} title={widget.title} icon={PanelsTopLeft} pageUrl={(threadId) => threadWidgetPageUrl(threadId, widget.widget)} />
})

/** A plot needs its thread to read the figure; a transcript outside one shows only its name. */
function PlotRow({ callId, title }: { callId: string; title: string }) {
  const actions = useContext(WidgetContext)
  return actions ? <ThreadPlot threadId={actions.threadId} callId={callId} title={title} /> : <p className="my-1 px-1 text-xs text-ink-muted">{title}</p>
}

registerUiPartRenderer(PLOT_UI_PART_TOOL, (part, next) => {
  const title = plotTitleOf(part.content)
  return title === null ? next() : <PlotRow callId={part.callId} title={title} />
})

// No browser tab of its own: the raw file URL is the app's origin, where an untrusted page would reach the app
registerUiPartRenderer(PREVIEW_UI_PART_TOOL, (part, next) => {
  const preview = filePreviewOf(part.content)
  return preview ? <ShownRow onOpen={({ open }) => open(fileTab(preview.file))} title={preview.title} icon={FileText} /> : next()
})

registerUiPartRenderer(ZETTELKASTEN_UI_PART_TOOL, (part, next) => {
  const note = writtenNoteOf(part.content)
  return note ? (
    <div className="my-2 max-w-md">
      <LibraryCard title={note.title} summary={note.summary} onOpen={() => openZettelkastenNote(note.name, note.title)}
        footer={<span className="flex items-center gap-1.5"><LibraryBig aria-hidden className="h-3 w-3" />Zettelkasten</span>} />
    </div>
  ) : next()
})

registerUiPartRenderer(WIDGET_ERROR_UI_PART_TOOL, (part, next) => {
  const error = widgetErrorOf(part.content)
  if (!error) return next()
  return (
    <p className="my-1 flex items-center gap-1.5 px-1 text-xs text-ink-muted">
      <TriangleAlert size={12} aria-hidden="true" className="shrink-0" />
      <span className="min-w-0 truncate" title={error.message}>
        Script error in {error.title}: {error.message}{error.isPending && " (sent with your next message)"}
      </span>
    </p>
  )
})
