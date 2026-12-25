// The full-screen view of what a phone session shows (`shown.tsx`): a widget, a file or the worktree's app preview.
// - A widget shows its newest version, so an agent's edit updates it while open; its script errors go to the agent as on the desktop
// - Untrusted pages stay in `HtmlFrame`; only a widget's sandboxed page and the preview open in a browser tab of their own
// - Opening the app preview starts it, and it is kept while shown here (`useWorkspacePreview.ts`); going back leaves it to its idle stop
"use client"

import { useEffect, useRef, useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { ChevronLeft, ExternalLink, RotateCw } from "lucide-react"
import { HtmlFrame } from "@/components/content/HtmlFrame"
import { isFramed, PreviewBody } from "@/features/pi/PreviewBody"
import { usePreviewControl, useWorkspacePreview } from "@/features/pi/useWorkspacePreview"
import { useThreadSelector } from "@/features/threads/useThread"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { reportWidgetError, threadWidgetPageUrl, type LiveThreadState } from "@/lib/client"
import { newestWidgets, shownFiles } from "@/lib/domain/threads"
import { baseName } from "@/lib/paths"
import { FileReader } from "../files/FileReader"
import { EmptyNote, ICON_BUTTON } from "../ui"
import type { Shown } from "./shown"

const selectUiParts = (state: LiveThreadState) => state.thread.uiParts

function FullScreen({ title, actions, onClose, children }: { title: string; actions?: ReactNode; onClose: () => void; children: ReactNode }) {
  const viewRef = useRef<HTMLElement>(null)
  useEscapeLayer(onClose, true)
  useEffect(() => {
    const opener = document.activeElement
    viewRef.current?.focus()
    return () => { if (opener instanceof HTMLElement) opener.focus({ preventScroll: true }) }
  }, [])
  return createPortal(
    <section ref={viewRef} role="dialog" aria-modal="true" aria-label={title} tabIndex={-1}
      className="fixed inset-0 z-40 flex flex-col bg-paper pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)] text-ink outline-none">
      <header className="flex min-h-14 shrink-0 items-center gap-1 border-b border-divider px-2 pt-[env(safe-area-inset-top)]">
        <button type="button" aria-label="Back to the chat" onClick={onClose} className={ICON_BUTTON}><ChevronLeft className="h-5 w-5" aria-hidden="true" /></button>
        <h2 className="min-w-0 flex-1 truncate text-base font-medium">{title}</h2>
        {actions}
      </header>
      <div className="flex min-h-0 flex-1 flex-col">{children}</div>
    </section>,
    document.body,
  )
}

function NewTabLink({ href }: { href: string }) {
  return <a href={href} target="_blank" rel="noreferrer" aria-label="Open in a new browser tab" className={ICON_BUTTON}><ExternalLink className="h-5 w-5" aria-hidden="true" /></a>
}

interface ShownProps {
  threadId: string
  onClose: () => void
}

function WidgetView({ threadId, widget: id, onClose }: ShownProps & { widget: string }) {
  const parts = useThreadSelector(threadId, selectUiParts)
  const widget = newestWidgets(parts).get(id)
  if (!widget) return <FullScreen title="Widget" onClose={onClose}><EmptyNote>This session shows no such widget</EmptyNote></FullScreen>
  return (
    <FullScreen title={widget.title} onClose={onClose} actions={<NewTabLink href={threadWidgetPageUrl(threadId, id)} />}>
      {/* Losing a report only costs the agent the hint, the user sees the broken page either way */}
      <HtmlFrame html={widget.html} title={widget.title} isFilling onScriptError={(message) => void reportWidgetError(threadId, id, message).catch(() => {})} />
    </FullScreen>
  )
}

function ShownFileView({ threadId, file, onClose }: ShownProps & { file: string }) {
  const parts = useThreadSelector(threadId, selectUiParts)
  const title = shownFiles(parts).find((shown) => shown.file === file)?.title ?? baseName(file)
  return <FullScreen title={title} onClose={onClose}><FileReader path={file} title={title} /></FullScreen>
}

function AppPreviewView({ threadId, onClose }: ShownProps) {
  const { preview, readError } = useWorkspacePreview(threadId, true)
  const control = usePreviewControl(threadId)
  const { start } = control
  useEffect(start, [start])
  const [reloadRound, setReloadRound] = useState(0)
  const actions = preview?.url && isFramed(preview) && (
    <>
      <button type="button" aria-label="Reload the preview" onClick={() => setReloadRound((round) => round + 1)} className={ICON_BUTTON}><RotateCw className="h-4 w-4" aria-hidden="true" /></button>
      <NewTabLink href={preview.url} />
    </>
  )
  return (
    <FullScreen title="App preview" onClose={onClose} actions={actions}>
      {preview ? <PreviewBody preview={preview} actions={control} reloadRound={reloadRound} />
        : <EmptyNote>{preview === null ? "This session has no app preview" : readError ?? "Loading…"}</EmptyNote>}
    </FullScreen>
  )
}

export function ShownView({ shown, ...props }: ShownProps & { shown: Shown }) {
  if (shown.kind === "widget") return <WidgetView {...props} widget={shown.id} />
  if (shown.kind === "file") return <ShownFileView {...props} file={shown.id} />
  return <AppPreviewView {...props} />
}
