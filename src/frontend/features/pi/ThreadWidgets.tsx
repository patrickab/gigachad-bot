// Widgets of a thread (tool `show_widget`): HTML pages the agent shows, each a row in the transcript and a tab of the file panel.
// - A version is a UI-only part `{widget, title, html}`; a tab always shows the newest one, so an edit updates an open tab
// - A new version opens and comes to the front by itself only when it arrives live in the thread the user is looking at;
//   loaded ones and those of a background tab wait for a click on their row
// - A script error of an open widget goes to the backend, which hands it to the agent with the next message; its row says so
// - Untrusted pages: framed by `HtmlFrame`, and as a browser tab of their own served in a sandbox (`threadWidgetPageUrl`)
// - `PiTab.tsx` wraps its thread in `ThreadWidgets`; a transcript outside it shows the rows without the button.
//   Importing this module registers the row
"use client"

import { createContext, useCallback, useContext, useEffect, useEffectEvent, useMemo, useState, type ReactNode } from "react"
import { ExternalLink, PanelsTopLeft, TriangleAlert } from "lucide-react"
import { useTabActive } from "@/contexts/TabContext"
import { HtmlFrame } from "@/features/conversation/tools/HtmlFrame"
import { PinnedPanel, useRevealPanelTab } from "@/features/editor/FilePanel"
import { registerUiPartRenderer } from "@/features/threads/renderers"
import { useThreadSelector } from "@/features/threads/useThread"
import { liveThread, reportWidgetError, threadWidgetPageUrl, type LiveThreadState } from "@/lib/client"
import { WIDGET_ERROR_UI_PART_TOOL, WIDGET_UI_PART_TOOL, widgetErrorOf, widgetOf, type ThreadWidget, type UiPart } from "@/lib/domain/threads"

/** The panel's pinned tabs after the preview (3). */
const WIDGET_TAB_ORDER = 4
const ROW_ACTION_CLASS = "rounded p-0.5 text-ink-subtle hover:text-ink focus-visible:outline focus-visible:outline-1"

interface WidgetActions {
  threadId: string
  open: (widget: string) => void
}

const WidgetContext = createContext<WidgetActions | null>(null)

const tabId = (widget: string) => `widget-${widget}`
const selectUiParts = (state: LiveThreadState) => state.thread.uiParts

/** The newest version of every widget, by id. */
function newestWidgets(parts: readonly UiPart[]): Map<string, ThreadWidget> {
  const widgets = parts.flatMap((part) => (part.tool === WIDGET_UI_PART_TOOL ? widgetOf(part.content) ?? [] : []))
  return new Map(widgets.map((widget) => [widget.widget, widget]))
}

/** Call `onArrived` with each widget version that arrives in the loaded thread after mounting. */
function useArrivingWidgets(threadId: string, onArrived: (widget: string) => void): void {
  const arrived = useEffectEvent(onArrived)
  useEffect(() => {
    const { store } = liveThread(threadId)
    // Parts are read apart from the thread's items, so "loaded" alone does not tell an old part from a new one: its time does
    const mountedAt = Date.now()
    const handled = new Set<string>()
    const checkParts = () => {
      for (const part of selectUiParts(store.get())) {
        if (part.tool !== WIDGET_UI_PART_TOOL || handled.has(part.callId)) continue
        handled.add(part.callId)
        const widget = widgetOf(part.content)
        if (widget && Date.parse(part.at) > mountedAt) arrived(widget.widget)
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
  const [openIds, setOpenIds] = useState<readonly string[]>([])
  const isActive = useTabActive()
  const revealTab = useRevealPanelTab()

  const open = useCallback((widget: string) => {
    setOpenIds((ids) => (ids.includes(widget) ? ids : [...ids, widget]))
    revealTab(tabId(widget))
  }, [revealTab])
  // Losing a report only costs the agent the hint, the user sees the broken page either way
  const reportError = (widget: string, message: string) => void reportWidgetError(threadId, widget, message).catch(() => {})
  const close = (widget: string) => setOpenIds((ids) => ids.filter((id) => id !== widget))
  useArrivingWidgets(threadId, (widget) => {
    if (isActive && document.visibilityState === "visible") open(widget)
  })

  const actions = useMemo(() => ({ threadId, open }), [threadId, open])
  return (
    <WidgetContext.Provider value={actions}>
      {children}
      {openIds.map((id) => {
        const widget = widgets.get(id)
        return widget && (
          <PinnedPanel key={id} id={tabId(id)} label={widget.title} icon={PanelsTopLeft} order={WIDGET_TAB_ORDER} onClose={() => close(id)}>
            <HtmlFrame html={widget.html} title={widget.title} isFilling onScriptError={(message) => reportError(id, message)} />
          </PinnedPanel>
        )
      })}
    </WidgetContext.Provider>
  )
}

function WidgetRow({ widget }: { widget: ThreadWidget }) {
  const actions = useContext(WidgetContext)
  return (
    <div className="my-1 flex items-center gap-1 text-xs text-ink-muted">
      <button
        type="button"
        disabled={!actions}
        onClick={() => actions?.open(widget.widget)}
        className="flex min-w-0 items-center gap-1.5 rounded px-1 py-0.5 text-left hover:text-ink focus-visible:outline focus-visible:outline-1 disabled:hover:text-ink-muted"
      >
        <PanelsTopLeft size={12} aria-hidden="true" className="shrink-0" />
        <span className="truncate">{widget.title}</span>
      </button>
      {actions && (
        <a
          href={threadWidgetPageUrl(actions.threadId, widget.widget)}
          target="_blank"
          rel="noreferrer"
          aria-label={`Open ${widget.title} in a new browser tab`}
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
  return widget ? <WidgetRow widget={widget} /> : next()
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
